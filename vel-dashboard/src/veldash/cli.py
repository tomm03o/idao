"""Avvio: `python -m veldash --root runs --root C:\\...\\claude-work --external gemini=C:\\...\\vel-specie`."""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

from . import __version__
from .app import App
from .config import Settings
from .server import serve


def _p(s: str) -> Path:
    return Path(s).expanduser()


def build_settings(a: argparse.Namespace) -> Settings:
    roots = [_p(x) for x in (a.root or [])]
    kout = [_p(x) for x in (a.kaggle_out or [])]
    cwd = Path.cwd()
    if not kout and (cwd / "kaggle_out").is_dir():
        kout = [cwd / "kaggle_out"]
    if not roots:
        roots = [cwd]
    ext: list[tuple[str, Path]] = []
    for e in a.external or []:
        if "=" in e:
            label, path = e.split("=", 1)
        else:
            label, path = Path(e).name, e
        ext.append((label.strip() or Path(path).name, _p(path)))
    return Settings(
        roots=roots, kaggle_out=kout, external=ext, logs=[_p(x) for x in (a.log or [])],
        gpu_lock=[_p(x) for x in (a.gpu_lock or [])], host=a.host, port=a.port,
        cache_dir=_p(a.cache_dir) if a.cache_dir else Path.home() / ".veldash" / "cache",
        scan_interval=a.scan_interval, stale_s=a.stale_min * 60.0, index_all=not a.no_index_all,
        kaggle=not a.no_kaggle, kaggle_interval=a.kaggle_interval, kaggle_pull=a.kaggle_pull,
        kaggle_filter=a.kaggle_filter, kaggle_refs=a.kaggle_ref or [], proc_patterns=a.proc_pattern or [],
        allow_remote=a.allow_remote, all_gpu_procs=a.all_gpu_procs)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="veldash", description="Dashboard web locale (sola lettura) per gli esperimenti dei Vel")
    ap.add_argument("--root", action="append", metavar="DIR",
                    help="cartella con run/esperimenti (scansione ricorsiva); ripetibile. Default: cartella corrente")
    ap.add_argument("--kaggle-out", action="append", metavar="DIR",
                    help="dove kaggle_run.py scarica gli output (default: ./kaggle_out se esiste); il primo e' anche la destinazione dei pull")
    ap.add_argument("--external", action="append", metavar="ETICHETTA=DIR",
                    help="cartella di un altro progetto da leggere (es. gemini=C:\\...\\vel-specie); ripetibile")
    ap.add_argument("--log", action="append", metavar="PATH", help="file o cartella di log aggiuntivi")
    ap.add_argument("--gpu-lock", action="append", metavar="FILE", help="percorso del file GPU_LOCK (altrimenti cerca vicino alle radici)")
    ap.add_argument("--host", default="127.0.0.1", help="indirizzo di ascolto (default 127.0.0.1, solo questa macchina)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allow-remote", action="store_true", help="accetta Host diversi da localhost (non farlo su reti non fidate)")
    ap.add_argument("--cache-dir", default=None, help="cache degli indici dei run finiti (default ~/.veldash/cache)")
    ap.add_argument("--scan-interval", type=float, default=10.0)
    ap.add_argument("--stale-min", type=float, default=15.0, help="minuti senza scritture oltre i quali un run 'running' e' dato per fermo")
    ap.add_argument("--no-index-all", action="store_true", help="indicizza solo run vivi e run aperti (meno CPU all'avvio)")
    ap.add_argument("--proc-pattern", action="append", metavar="TESTO", help="altro testo che identifica i processi dei job")
    ap.add_argument("--all-gpu-procs", action="store_true",
                    help="nella vista Macchina elenca anche i processi non-job che usano la GPU (browser, VPN, launcher...)")
    ap.add_argument("--no-kaggle", action="store_true", help="non interrogare Kaggle")
    ap.add_argument("--kaggle-interval", type=float, default=120.0, help="secondi tra due controlli dello stato (default 120)")
    ap.add_argument("--kaggle-pull", choices=["auto", "off"], default="auto",
                    help="auto: scarica l'output di un kernel appena concluso in --kaggle-out; off: solo stato")
    ap.add_argument("--kaggle-filter", default="vel-", help="mostra solo i kernel il cui nome inizia cosi' ('' = tutti)")
    ap.add_argument("--kaggle-ref", action="append", metavar="UTENTE/KERNEL", help="kernel da seguire in aggiunta")
    ap.add_argument("--open", action="store_true", help="apre il browser")
    ap.add_argument("--version", action="version", version=f"veldash {__version__}")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    s = build_settings(a)
    if s.host not in ("127.0.0.1", "localhost", "::1") and not s.allow_remote:
        print("RIFIUTO: --host diverso da loopback richiede --allow-remote (la dashboard mostra log e percorsi locali).", file=sys.stderr)
        return 2
    app = App(s)
    srv = None
    port0 = s.port
    for k in range(20):
        s.port = port0 + k
        try:
            srv = serve(app, s)
            break
        except OSError:
            continue
    if srv is None:
        print(f"nessuna porta libera tra {port0} e {port0 + 19}", file=sys.stderr)
        return 1
    app.start()
    url = f"http://{'localhost' if s.host in ('127.0.0.1',) else s.host}:{s.port}/"
    print(f"veldash {__version__}  ->  {url}   (sola lettura, Ctrl+C per fermare)")
    for src in s.sources():
        print(f"  {src.kind:9s} {src.path}{'' if src.path.exists() else '   [NON ESISTE]'}")
    if not s.kaggle:
        print("  kaggle: disattivato")
    if a.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        srv.server_close()
    return 0
