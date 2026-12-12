"""Stato dei kernel Kaggle e dei loro output scaricati.

La rete verso kaggle.com passa SOLO dalla CLI `kaggle` (installata dall'utente), che legge da sola
`~/.kaggle/access_token` o `KAGGLE_API_TOKEN`. Questo modulo non apre mai quei file, non li copia,
non li passa a nessuno e ripulisce ogni riga di output prima di mostrarla (`util.scrub`).
La dashboard non lancia ne' ferma kernel: legge lo stato (`kernels list/status`) e, se abilitato,
scarica l'output di un kernel appena concluso (stesso comando di `kaggle/kaggle_run.py pull`).
"""
from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .config import Settings
from .util import atomic_write_json, clean, read_json, scrub

STATUS_RE = re.compile(r'status\s+"?([A-Za-z_.]+)"?')
FAIL_RE = re.compile(r'(?i)failure message:?\s*"?(.*?)"?\s*$')
MAX_SUMMARY_BYTES = 600_000


def parse_status(txt: str) -> tuple[str, str | None]:
    m = STATUS_RE.search(txt)
    st = (m.group(1) if m else txt.strip().splitlines()[0] if txt.strip() else "unknown")
    st = st.lower().replace("kernelworkerstatus.", "")
    fail = None
    for line in txt.splitlines():
        f = FAIL_RE.search(line.strip())
        if f and f.group(1):
            fail = f.group(1)[:500]
    return st, fail


def target_of(ref: str) -> str:
    slug = ref.split("/", 1)[-1]
    return slug[4:] if slug.startswith("vel-") else slug


class KagglePoller:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.cli = shutil.which("kaggle")
        self.kernels: dict[str, dict[str, Any]] = {}
        self.last_poll: float | None = None
        self.last_error: str | None = None
        self.polling = False
        self.pulling: str | None = None
        self.state_path = s.cache_dir / "kaggle_state.json"
        st = read_json(self.state_path, {})
        self.hist: dict[str, list[dict[str, Any]]] = st.get("hist", {}) if isinstance(st, dict) else {}
        self.pulled: dict[str, dict[str, Any]] = st.get("pulled", {}) if isinstance(st, dict) else {}
        self._backoff = 0.0

    def start(self) -> None:
        if not self.s.kaggle:
            return
        threading.Thread(target=self._loop, name="veldash-kaggle", daemon=True).start()

    def poll_now(self) -> None:
        self.wake.set()

    # ---------------------------------------------------------------- CLI
    def _run(self, *args: str, timeout: float = 90.0) -> tuple[int, str, str]:
        assert self.cli
        try:
            r = subprocess.run([self.cli, *args], capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return 124, "", f"timeout dopo {timeout:.0f}s"
        except OSError as e:
            return 127, "", f"{type(e).__name__}: {e}"
        return r.returncode, scrub(r.stdout), scrub(r.stderr)

    def _list_mine(self) -> list[dict[str, str]]:
        rc, out, err = self._run("kernels", "list", "--mine", "--csv", "--page-size", "100")
        if rc != 0 and re.search(r"unrecognized|no such option|invalid choice", err + out, re.I):
            rc, out, err = self._run("kernels", "list", "--mine", "--csv")
        if rc != 0:
            raise RuntimeError(self._explain(err or out))
        rows = list(csv.DictReader(io.StringIO(out)))
        return [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in rows]

    @staticmethod
    def _explain(msg: str) -> str:
        m = msg.strip().splitlines()
        msg = " | ".join(x for x in m[-3:])[:400]
        if "403" in msg or "Forbidden" in msg:
            msg += " (kaggle.com non raggiungibile da questa rete, oppure token non valido)"
        elif "401" in msg or "Unauthorized" in msg:
            msg += " (token non valido o scaduto: rigenerarlo e salvarlo in ~/.kaggle/access_token)"
        return msg

    # ---------------------------------------------------------------- ciclo
    def _loop(self) -> None:
        while not self.stop.is_set():
            if self.cli:
                try:
                    self.poll()
                    self._backoff = 0.0
                except Exception as e:  # noqa: BLE001
                    self.last_error = scrub(f"{type(e).__name__}: {e}")
                    self._backoff = min(900.0, max(self.s.kaggle_interval, self._backoff * 2 or self.s.kaggle_interval))
            self.wake.wait(max(self.s.kaggle_interval, self._backoff))
            self.wake.clear()

    def poll(self) -> None:
        self.polling = True
        try:
            rows = self._list_mine()
            refs: dict[str, dict[str, str]] = {}
            flt = self.s.kaggle_filter
            for r in rows:
                ref = r.get("ref") or r.get("url", "").replace("https://www.kaggle.com/code/", "")
                if not ref or "/" not in ref:
                    continue
                if flt and not ref.split("/", 1)[1].startswith(flt):
                    continue
                refs[ref] = r
            for ref in self.s.kaggle_refs:
                refs.setdefault(ref, {})
            now = time.time()
            res: dict[str, dict[str, Any]] = {}
            for ref, row in refs.items():
                rc, out, err = self._run("kernels", "status", ref, timeout=60)
                if rc != 0:
                    res[ref] = {"ref": ref, "status": "errore", "error": self._explain(err or out), "title": row.get("title"),
                                "last_run": row.get("lastRunTime")}
                    continue
                st, fail = parse_status(out + "\n" + err)
                prev = self.hist.setdefault(ref, [])
                if not prev or prev[-1]["status"] != st:
                    prev.append({"status": st, "t": now})
                    del prev[:-60]
                first_running = next((h["t"] for h in reversed(prev) if h["status"] == "running"), None)
                # primo istante in cui l'abbiamo visto in "running" nell'ultima serie consecutiva
                if st == "running":
                    for h in reversed(prev):
                        if h["status"] == "running":
                            first_running = h["t"]
                        else:
                            break
                res[ref] = {"ref": ref, "status": st, "failure": fail, "title": row.get("title"),
                            "last_run": row.get("lastRunTime"), "history": list(prev), "running_since": first_running if st == "running" else None,
                            "target": target_of(ref), "checked": now}
            with self.lock:
                self.kernels = res
                self.last_poll = now
                self.last_error = None
            self._persist()
            if self.s.kaggle_pull == "auto":
                for ref, k in res.items():
                    if k["status"] == "complete":
                        self._maybe_pull(ref, k)
        finally:
            self.polling = False

    def _out_dir(self, ref: str) -> Path | None:
        base = self.s.kaggle_out[0] if self.s.kaggle_out else None
        return None if base is None else base / target_of(ref)

    def _maybe_pull(self, ref: str, k: dict[str, Any]) -> None:
        d = self._out_dir(ref)
        if d is None:
            return
        stamp = k.get("last_run") or ""
        done = self.pulled.get(ref)
        if done and done.get("stamp") == stamp:
            if done.get("rc") == 0 and any(d.rglob("summary.json")):
                return
            if time.time() - done.get("t", 0) < 600:  # scaricamento fallito: non martellare, riprova dopo 10 min
                return
        self.pulling = ref
        try:
            d.mkdir(parents=True, exist_ok=True)
            rc, out, err = self._run("kernels", "output", ref, "-p", str(d), "-o", timeout=1800)
            self.pulled[ref] = {"stamp": stamp, "t": time.time(), "rc": rc, "message": (err or out).strip()[-300:] if rc else None}
            self._persist()
        finally:
            self.pulling = None

    def _persist(self) -> None:
        try:
            atomic_write_json(self.state_path, {"hist": self.hist, "pulled": self.pulled})
        except OSError:
            pass

    # ---------------------------------------------------------------- output scaricati
    def outputs(self) -> list[dict[str, Any]]:
        res = []
        for base in self.s.kaggle_out:
            if not base.is_dir():
                continue
            cands = sorted({p.parent for p in base.rglob("summary.json") if len(p.relative_to(base).parts) <= 4})
            for d in cands:
                raw_size = (d / "summary.json").stat().st_size
                summ = read_json(d / "summary.json") if raw_size <= MAX_SUMMARY_BYTES else {"error": "summary.json troppo grande"}
                logs = []
                ld = d / "logs"
                if ld.is_dir():
                    logs = [{"name": p.name, "size": p.stat().st_size, "mtime": p.stat().st_mtime,
                             "rel": str(p.relative_to(base))} for p in sorted(ld.glob("*.log"))]
                curves = [str(p.relative_to(base)) for p in sorted(d.rglob("curve*.jsonl"))[:20]]
                state = read_json(d / "state.json") or (summ or {}).get("state")
                try:
                    rel = str(d.relative_to(base))
                except ValueError:
                    rel = str(d)
                res.append({"root": str(base), "dir": rel or ".", "target": d.name if d != base else base.name,
                            "summary": clean(summ), "selfcheck": clean(read_json(d / "selfcheck.json")),
                            "state": clean(state), "logs": logs, "curves": curves,
                            "mtime": (d / "summary.json").stat().st_mtime})
        return res

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            ks = [dict(v) for v in self.kernels.values()]
        return {"enabled": self.s.kaggle, "cli": self.cli, "kernels": ks, "last_poll": self.last_poll,
                "last_error": self.last_error, "polling": self.polling, "pulling": self.pulling,
                "interval_s": self.s.kaggle_interval, "pull_mode": self.s.kaggle_pull,
                "filter": self.s.kaggle_filter, "pulled": self.pulled, "outputs": self.outputs(),
                "kaggle_out": [str(p) for p in self.s.kaggle_out]}
