"""Lettura incrementale degli eventi di un run, tollerante ai file in scrittura.

Un run in corso ha shard `events/NNNNNN.jsonl.gz` il cui ultimo archivio gzip è TRONCATO (il writer
non ha ancora chiuso il file) e/o un unico `events.jsonl` non compresso con l'ultima riga a metà.
Questo modulo mantiene per ogni file uno stato (offset compresso + stato dello zlib) e a ogni giro
restituisce soltanto le righe complete nuove, senza rileggere da capo e senza mai sollevare per EOF.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Iterator

from .util import open_shared

MAX_READ = 32 * 1024 * 1024  # byte compressi/grezzi letti da un file per giro


class _FileTail:
    """Stato di un singolo file di eventi."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.gz = path.name.endswith(".gz")
        self.reset()

    def reset(self) -> None:
        self.pos = 0                 # byte del file già consegnati al decompressore / già letti
        self.carry = b""             # parte finale di riga non ancora terminata
        self.dec = zlib.decompressobj(zlib.MAX_WBITS | 16) if self.gz else None
        self.error: str | None = None
        self.lines = 0

    def poll(self) -> list[bytes]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.pos:  # file riscritto/troncato: ricomincia
            self.reset()
        if size == self.pos or self.error:
            return []
        try:
            with open_shared(self.path) as fh:
                fh.seek(self.pos)
                raw = fh.read(min(size - self.pos, MAX_READ))
        except OSError as e:
            self.error = f"{type(e).__name__}: {e}"
            return []
        self.pos += len(raw)
        if self.gz:
            out = bytearray()
            data = raw
            while data:
                try:
                    out += self.dec.decompress(data)  # type: ignore[union-attr]
                except zlib.error as e:
                    self.error = f"gzip: {e}"
                    break
                if self.dec.eof:  # type: ignore[union-attr]
                    data = self.dec.unused_data  # type: ignore[union-attr]
                    self.dec = zlib.decompressobj(zlib.MAX_WBITS | 16)
                else:
                    data = b""
            chunk = bytes(out)
        else:
            chunk = raw
        buf = self.carry + chunk
        if not buf:
            return []
        cut = buf.rfind(b"\n")
        if cut < 0:
            self.carry = buf
            return []
        self.carry = buf[cut + 1:]
        lines = buf[:cut].split(b"\n")
        self.lines += len(lines)
        return lines

    @property
    def backlog(self) -> bool:
        try:
            return self.path.stat().st_size > self.pos
        except OSError:
            return False


class EventStream:
    """Tutti i file di eventi di un run, letti in modo incrementale e in ordine."""

    def __init__(self, run_dir: Path) -> None:
        self.dir = Path(run_dir)
        self.files: dict[Path, _FileTail] = {}
        self.bad_lines = 0
        self.errors: dict[str, str] = {}

    def _discover(self) -> list[Path]:
        found: list[Path] = []
        ev = self.dir / "events"
        if ev.is_dir():
            found += sorted(ev.glob("*.jsonl.gz")) + sorted(ev.glob("*.jsonl"))
        for name in ("events.jsonl", "events.jsonl.gz"):
            if (self.dir / name).is_file():
                found.append(self.dir / name)
        return found

    def signature(self) -> tuple:
        sig = []
        for p in self._discover():
            try:
                st = p.stat()
                sig.append((p.name, st.st_size, int(st.st_mtime_ns)))
            except OSError:
                pass
        return tuple(sig)

    def total_bytes(self) -> int:
        return sum(s[1] for s in self.signature())

    def last_write_age(self) -> float | None:
        import time

        sig = self.signature()
        if not sig:
            return None
        return max(0.0, time.time() - max(s[2] for s in sig) / 1e9)

    def poll(self, max_events: int = 200_000) -> Iterator[dict[str, Any]]:
        """Eventi nuovi dall'ultima chiamata. Si ferma dopo ~max_events (richiamare per continuare)."""
        n = 0
        paths = self._discover()
        # un file sparito (run riscritto) invalida lo stato: il chiamante lo rileva con `reset_needed`
        for p in paths:
            ft = self.files.get(p)
            if ft is None:
                ft = self.files[p] = _FileTail(p)
            while True:
                lines = ft.poll()
                if ft.error:
                    self.errors[p.name] = ft.error
                if not lines:
                    break
                for ln in lines:
                    if not ln.strip():
                        continue
                    try:
                        ev = json.loads(ln)
                    except ValueError:
                        self.bad_lines += 1
                        continue
                    if isinstance(ev, dict) and "type" in ev:
                        yield ev
                        n += 1
                    else:
                        self.bad_lines += 1
                if n >= max_events:
                    return
                if not ft.backlog:
                    break

    def reset_needed(self) -> bool:
        """True se un file già letto è sparito o si è accorciato (run rilanciato nella stessa cartella)."""
        current = set(self._discover())
        if any(p not in current for p in self.files):
            return True
        for p, ft in self.files.items():
            try:
                if p.stat().st_size < ft.pos:
                    return True
            except OSError:
                return True
        return False

    @property
    def backlog(self) -> bool:
        if any(ft.backlog for ft in self.files.values()):
            return True
        return any(p not in self.files for p in self._discover())


def tail_text(path: Path, max_bytes: int = 65536) -> tuple[str, int, bool]:
    """Ultimi `max_bytes` di un file di testo. Ritorna (testo, dimensione totale, troncato)."""
    size = path.stat().st_size
    start = max(0, size - max_bytes)
    with open_shared(path) as fh:
        fh.seek(start)
        data = fh.read(max_bytes)
    if start > 0:
        nl = data.find(b"\n")
        if 0 <= nl < len(data) - 1:
            data = data[nl + 1:]
    return data.decode("utf-8", errors="replace"), size, start > 0
