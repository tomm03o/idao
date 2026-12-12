"""Navigazione e lettura in sola lettura dei file sotto le radici configurate.

Ogni percorso arriva come (id sorgente, percorso relativo) e viene risolto e confinato dentro la
radice (anche contro symlink e `..`). File con nomi da credenziali non si elencano e non si leggono.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

from .config import Settings, Source
from .tail import tail_text
from .util import clean, is_denied, is_inside, open_shared, read_text, scrub

TEXT_EXT = {".log", ".txt", ".md", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".py", ".sh", ".ps1", ".bat", ".csv", ".tsv",
            ".out", ".err", ".rst"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
LOG_EXT = {".log", ".out", ".err", ".txt"}
MAX_JSON = 6 * 1024 * 1024
MAX_RAW = 25 * 1024 * 1024
MAX_LIST = 600


class FileError(Exception):
    def __init__(self, status: int, msg: str) -> None:
        super().__init__(msg)
        self.status = status
        self.msg = msg


class Files:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.sources = {x.id: x for x in s.sources()}
        self._logs_cache: tuple[float, list[dict[str, Any]]] | None = None

    # ---------------------------------------------------------------- risoluzione
    def resolve(self, sid: str, rel: str) -> tuple[Source, Path]:
        src = self.sources.get(sid)
        if src is None:
            raise FileError(404, "sorgente sconosciuta")
        rel = rel.replace("\\", "/").lstrip("/")
        p = src.path / rel if rel else src.path
        if any(part == ".." for part in Path(rel).parts):
            raise FileError(403, "percorso non consentito")
        if not is_inside(p, src.path):
            raise FileError(403, "percorso fuori dalla radice")
        if is_denied(p):
            raise FileError(403, "file riservato (credenziali)")
        if not p.exists():
            raise FileError(404, "non trovato")
        return src, p

    def rel(self, src: Source, p: Path) -> str:
        try:
            return p.resolve().relative_to(src.path.resolve()).as_posix()
        except ValueError:
            return p.name

    # ---------------------------------------------------------------- elenco
    def list_dir(self, sid: str, rel: str) -> dict[str, Any]:
        src, d = self.resolve(sid, rel)
        if not d.is_dir():
            raise FileError(400, "non e' una cartella")
        ents = []
        try:
            it = sorted(os.scandir(d), key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
        except OSError as e:
            raise FileError(403, str(e)) from None
        for e in it[:MAX_LIST]:
            if is_denied(e.name):
                continue
            try:
                st = e.stat()
                isd = e.is_dir()
            except OSError:
                continue
            ents.append({"name": e.name, "dir": isd, "size": None if isd else st.st_size, "mtime": st.st_mtime,
                         "kind": "dir" if isd else self.kind(Path(e.name))})
        return {"source": sid, "path": self.rel(src, d), "entries": ents, "truncated": len(it) > MAX_LIST}

    @staticmethod
    def kind(p: Path) -> str:
        n = p.name.lower()
        ext = p.suffix.lower()
        if n.endswith(".jsonl") or n.endswith(".jsonl.gz"):
            return "jsonl"
        if ext == ".json":
            return "json"
        if ext in IMAGE_EXT:
            return "image"
        if ext in (".csv", ".tsv"):
            return "csv"
        if ext in TEXT_EXT or n in ("collab_log.md", "gpu_lock"):
            return "text"
        return "binary"

    # ---------------------------------------------------------------- lettura
    def read(self, sid: str, rel: str, tail: int = 65536, head: bool = False) -> dict[str, Any]:
        src, p = self.resolve(sid, rel)
        if p.is_dir():
            raise FileError(400, "e' una cartella")
        st = p.stat()
        kind = self.kind(p)
        base = {"source": sid, "path": self.rel(src, p), "name": p.name, "size": st.st_size, "mtime": st.st_mtime, "kind": kind}
        if kind == "image":
            return {**base, "raw": True}
        if kind == "json":
            if st.st_size > MAX_JSON:
                return {**base, "kind": "text", **self._text(p, tail, head)}
            try:
                return {**base, "json": clean(json.loads(read_text(p)))}
            except (ValueError, OSError):
                return {**base, "kind": "text", **self._text(p, tail, head)}
        if kind == "jsonl":
            return {**base, **self.jsonl(p)}
        if kind == "csv":
            return {**base, **self.csv(p)}
        if kind == "text":
            return {**base, **self._text(p, tail, head)}
        raise FileError(415, "formato non visualizzabile (binario)")

    def _text(self, p: Path, tail: int, head: bool) -> dict[str, Any]:
        tail = max(1024, min(int(tail), 2_000_000))
        if head:
            with open_shared(p) as fh:
                data = fh.read(tail)
            return {"text": scrub(data.decode("utf-8", errors="replace")), "truncated": p.stat().st_size > tail, "head": True}
        txt, size, trunc = tail_text(p, tail)
        return {"text": scrub(txt), "truncated": trunc, "size": size}

    # ---------------------------------------------------------------- tabelle e serie
    @staticmethod
    def _flat(rec: Any, prefix: str = "", out: dict[str, Any] | None = None, depth: int = 0) -> dict[str, Any]:
        out = {} if out is None else out
        if isinstance(rec, dict):
            for k, v in rec.items():
                if isinstance(v, dict) and depth < 3:
                    Files._flat(v, f"{prefix}{k}.", out, depth + 1)
                else:
                    out[f"{prefix}{k}"] = v
        return out

    def jsonl(self, p: Path, max_lines: int = 60_000) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        n = bad = 0
        try:
            raw_fh = open_shared(p)
            stream = gzip.GzipFile(fileobj=raw_fh) if p.name.endswith(".gz") else raw_fh
            with io.TextIOWrapper(stream, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    n += 1
                    if n > max_lines:
                        break
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        bad += 1
                        continue
                    if isinstance(rec, dict):
                        rows.append(self._flat(rec))
        except (OSError, EOFError):
            pass  # gz troncato: si usa cio' che e' leggibile
        cols: dict[str, list[Any]] = {}
        for i, r in enumerate(rows):
            for k, v in r.items():
                if isinstance(v, bool):
                    v = int(v)
                if isinstance(v, (int, float)):
                    cols.setdefault(k, [None] * len(rows))[i] = v if v == v and abs(v) != float("inf") else None
        lists: dict[str, list[Any]] = {}
        for r in rows[-6:]:
            for k, v in r.items():
                if isinstance(v, list) and len(v) >= 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v[:50]):
                    lists.setdefault(k, []).append(v[:2000])
        step = max(1, len(rows) // 1500)
        idx = list(range(0, len(rows), step))
        series = {k: [v[i] for i in idx] for k, v in cols.items() if sum(x is not None for x in v) >= 1}
        xs = [k for k in ("episode", "round", "step", "epoch", "t", "tick", "iter", "iteration", "generation") if k in series]
        return {"jsonl": True, "n_rows": len(rows), "bad_rows": bad, "truncated": n > max_lines, "x_index": idx,
                "columns": sorted(series), "series": series, "x_candidates": xs,
                "last": clean([{k: v for k, v in r.items() if not isinstance(v, list)} for r in rows[-5:]]),
                "lists": lists}

    def csv(self, p: Path, max_rows: int = 5000) -> dict[str, Any]:
        try:
            raw = read_text(p, 4_000_000)
        except OSError as e:
            raise FileError(403, str(e)) from None
        delim = "\t" if p.suffix.lower() == ".tsv" else ","
        rd = csv.reader(io.StringIO(raw), delimiter=delim)
        rows = [r for _, r in zip(range(max_rows + 1), rd)]
        return {"csv": True, "header": rows[0] if rows else [], "rows": rows[1:], "truncated": len(rows) > max_rows}

    # ---------------------------------------------------------------- file grezzo (immagini)
    def raw(self, sid: str, rel: str) -> tuple[Path, str]:
        src, p = self.resolve(sid, rel)
        if not p.is_file():
            raise FileError(400, "non e' un file")
        if p.suffix.lower() not in IMAGE_EXT:
            raise FileError(415, "solo immagini")
        if p.stat().st_size > MAX_RAW:
            raise FileError(413, "file troppo grande")
        ct = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        return p, ct

    # ---------------------------------------------------------------- tutti i log
    def logs(self, force: bool = False) -> list[dict[str, Any]]:
        c = self._logs_cache
        if c and not force and time.time() - c[0] < 15:
            return c[1]
        out: list[dict[str, Any]] = []
        for src in self.sources.values():
            base = src.path
            if base.is_file():
                if base.suffix.lower() in LOG_EXT | {".md", ".jsonl"}:
                    st = base.stat()
                    out.append(self._logrow(src, base, base.name, st))
                continue
            stack = [(base, 0)]
            n = 0
            while stack and n < 4000:
                d, depth = stack.pop()
                n += 1
                try:
                    it = list(os.scandir(d))
                except OSError:
                    continue
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if depth < 6 and e.name not in {".git", "node_modules", "__pycache__", "arrays", "site-packages", ".venv"}:
                                stack.append((Path(e.path), depth + 1))
                        else:
                            low = e.name.lower()
                            if is_denied(e.name):
                                continue
                            if (Path(low).suffix in LOG_EXT or low in ("collab_log.md", "gpu_lock") or low.endswith("progress.jsonl")) \
                                    and not low.endswith(".jsonl.gz"):
                                out.append(self._logrow(src, Path(e.path), str(Path(e.path).relative_to(base).as_posix()), e.stat()))
                    except OSError:
                        continue
        out.sort(key=lambda r: -r["mtime"])
        out = out[:400]
        self._logs_cache = (time.time(), out)
        return out

    def find(self, pattern: str, max_depth: int = 6, limit: int = 60) -> list[dict[str, Any]]:
        """File che corrispondono a un glob (es. `curve*.jsonl`) sotto tutte le sorgenti."""
        import fnmatch

        out: list[dict[str, Any]] = []
        for src in self.sources.values():
            if not src.path.is_dir():
                continue
            stack = [(src.path, 0)]
            n = 0
            while stack and n < 4000:
                d, depth = stack.pop()
                n += 1
                try:
                    it = list(os.scandir(d))
                except OSError:
                    continue
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if depth < max_depth and e.name not in {".git", "node_modules", "__pycache__", "arrays", "events", "site-packages", ".venv"}:
                                stack.append((Path(e.path), depth + 1))
                        elif fnmatch.fnmatch(e.name.lower(), pattern.lower()) and not is_denied(e.name):
                            st = e.stat()
                            out.append({"source": src.id, "source_label": src.label,
                                        "path": Path(e.path).relative_to(src.path).as_posix(), "name": e.name,
                                        "dir": Path(e.path).parent.relative_to(src.path).as_posix(),
                                        "size": st.st_size, "mtime": st.st_mtime})
                    except OSError:
                        continue
        out.sort(key=lambda r: -r["mtime"])
        return out[:limit]

    def _logrow(self, src: Source, p: Path, rel: str, st: os.stat_result) -> dict[str, Any]:
        return {"source": src.id, "source_label": src.label, "path": rel if p != src.path else "", "name": p.name,
                "size": st.st_size, "mtime": st.st_mtime, "age_s": max(0.0, time.time() - st.st_mtime)}
