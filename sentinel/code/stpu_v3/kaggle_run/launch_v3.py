"""Lancia lo sweep Stage A v3 su Kaggle (TPU v5e-8) dal PC con la CLI `kaggle` già autenticata.

Stesso schema del lancio v1 (`vel-specie/sentinel_tpu/kaggle_run/launch.py`): codice e corpus viaggiano come
dataset PRIVATI, un notebook PRIVATO li estrae e lancia `sweep.py`.

    python kaggle_run/launch_v3.py prepare --beth DIR --sgym DIR --theia DIR   # costruisce il corpus in ./corpus_v3
    python kaggle_run/launch_v3.py plan                                        # non tocca Kaggle
    python kaggle_run/launch_v3.py push --yes --total-min 450                  # carica e avvia (consuma quota TPU)
    python kaggle_run/launch_v3.py status | logs -f | pull

Il notebook ESCE SUBITO se JAX non vede una TPU (--require tpu): se l'account ha la verifica d'identità
ancora bloccata la TPU non viene assegnata e si finisce su 4 CPU; meglio fermarsi dopo 2 minuti che
bruciare ore. Con `--require gpu` usa 2xT4 (solo se lo decidi tu).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("KAGGLE_USER", "utenticationgsg")
CODE_SLUG, CORPUS_SLUG = "sentinel-v3-code", "sentinel-v3-corpus"
KERNEL_SLUG = os.environ.get("SENTINEL_KERNEL_SLUG", "sentinel-stage-a-v3-sweep")
INCLUDE = ("stpu", "schema", "tests", "pyproject.toml", "sweep.py", "evaluate.py", "run_v3.py", "prepare_data.py")
CORPUS_DIR = ROOT / "corpus_v3"


def kaggle_exe() -> str:
    for c in (os.environ.get("KAGGLE_EXE"), shutil.which("kaggle"),
              r"C:\Users\deste\claude-work\venv_core\Scripts\kaggle.exe"):
        if c and Path(c).exists():
            return c
    raise SystemExit("CLI kaggle non trovata: imposta KAGGLE_EXE o `pip install kaggle`")


def run(*args: str, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    if not quiet:
        print("$ kaggle " + " ".join(args), flush=True)
    r = subprocess.run([kaggle_exe(), *args], text=True, capture_output=True)
    if not quiet:
        for s in (r.stdout, r.stderr):
            if s and s.strip():
                print(s.strip(), flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {args[0]} fallito (rc={r.returncode})")
    return r


def pack_code(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    tar = dest / "stpu_v3_code.tar.gz"
    n = 0
    with tarfile.open(tar, "w:gz") as tf:
        for sub in INCLUDE:
            p = ROOT / sub
            for f in ([p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]):
                if "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                tf.add(f, arcname=str(f.relative_to(ROOT)).replace("\\", "/")); n += 1
    print(f"codice: {n} file, {tar.stat().st_size / 1024:.0f} KB", flush=True)
    return tar


def notebook(cells: list[str]) -> dict:
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "id": f"c{i}",
                       "source": [ln + "\n" for ln in src.splitlines()]} for i, src in enumerate(cells)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def build_cells(sweep_args: list[str], require: str) -> list[str]:
    return [
        """import glob, os, shutil, subprocess, sys, tarfile
from pathlib import Path
CODE = Path('/kaggle/working/code')
shutil.rmtree(CODE, ignore_errors=True)
tars = sorted(glob.glob('/kaggle/input/**/stpu_v3_code.tar.gz', recursive=True))
assert tars, 'stpu_v3_code.tar.gz non trovato: ' + str(glob.glob('/kaggle/input/*'))
CODE.mkdir(parents=True)
with tarfile.open(tars[0], 'r:gz') as tf:
    tf.extractall(CODE)
metas = sorted(glob.glob('/kaggle/input/**/meta.json', recursive=True))
assert metas, 'corpus (meta.json) non trovato sotto /kaggle/input'
DATA = Path(metas[0]).parent
print('codice', CODE, '| corpus', DATA, sorted(p.name for p in DATA.iterdir()))
""",
        f"""REQUIRE = {require!r}
def probe():
    r = subprocess.run([sys.executable, '-c', 'import jax; d = jax.devices(); print(len(d), d[0].platform, d[0].device_kind, jax.__version__)'],
                       capture_output=True, text=True)
    return (r.stdout.strip() or r.stderr.strip()[-400:])
print('nodi TPU:', sorted(glob.glob('/dev/accel*')) + sorted(glob.glob('/dev/vfio/[0-9]*')), '| CPU:', os.cpu_count())
print('JAX prima:', probe())
if REQUIRE == 'tpu' and ' tpu ' not in ' ' + probe() + ' ':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'jax[tpu]'], check=False)
if REQUIRE == 'gpu' and ' gpu ' not in ' ' + probe() + ' ' and ' cuda ' not in probe():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'jax[cuda12]'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'flax', 'optax', 'pyarrow', 'scipy'], check=True)
final = probe()
print('JAX finale:', final)
if REQUIRE != 'any' and (' ' + REQUIRE + ' ') not in ' ' + final + ' ':
    raise SystemExit('richiesto ' + REQUIRE + ' ma JAX vede: ' + final + '. FERMO SUBITO per non bruciare ore su CPU.')
""",
        f"""ARGS = {json.dumps(sweep_args)}
env = {{**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONPATH': str(CODE), 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'}}
cmd = [sys.executable, '-u', 'sweep.py', '--data', str(DATA), '--out', '/kaggle/working/sweep', *ARGS]
print('COMANDO:', ' '.join(cmd), flush=True)
p = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
rc = p.wait()
print('sweep rc =', rc, flush=True)
assert rc == 0, 'sweep fallito, vedi il log sopra'
""",
        """out = Path('/kaggle/working/sweep')
print('output:', sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 2**30, 'GiB')
s = out / 'sweep_summary.json'
print(s.read_text()[:8000] if s.exists() else 'nessun sweep_summary.json')
""",
    ]


def write_kernel_dir(d: Path, sweep_args: list[str], require: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    nb = d / f"{KERNEL_SLUG}.ipynb"
    nb.write_text(json.dumps(notebook(build_cells(sweep_args, require)), indent=1), encoding="utf-8")
    meta = {"id": f"{USER}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": nb.name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": require == "gpu", "enable_tpu": require == "tpu",
            "enable_internet": True,
            "dataset_sources": [f"{USER}/{CODE_SLUG}", f"{USER}/{CORPUS_SLUG}"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def push_dataset(slug: str, folder: Path) -> None:
    ref = f"{USER}/{slug}"
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": ref, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    exists = run("datasets", "status", ref, check=False, quiet=True).returncode == 0
    if exists:
        run("datasets", "version", "-p", str(folder), "-m", time.strftime("update %Y%m%d-%H%M%S"), "-q")
    else:
        run("datasets", "create", "-p", str(folder), "-q")
    for _ in range(60):
        if "ready" in run("datasets", "status", ref, check=False, quiet=True).stdout.strip().lower():
            print(f"dataset {ref} pronto", flush=True)
            return
        time.sleep(6)
    raise SystemExit(f"dataset {ref} non diventa 'ready'")


def sweep_args_from(a) -> list[str]:
    out = ["--total-min", str(a.total_min), "--batch-size", str(a.batch_size), "--max-epochs", str(a.max_epochs)]
    if a.only:
        out += ["--only", *a.only]
    return out


def cmd_prepare(a):
    CORPUS_DIR.mkdir(exist_ok=True)
    cmd = [sys.executable, str(ROOT / "prepare_data.py"), "--out", str(CORPUS_DIR)]
    for k in ("beth", "sgym", "theia"):
        if getattr(a, k):
            cmd += [f"--{k}", getattr(a, k)]
    cmd += ["--max-theia-events", str(a.max_theia_events)]
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def cmd_plan(a):
    args = sweep_args_from(a)
    print(json.dumps({"kernel": f"{USER}/{KERNEL_SLUG}", "datasets": [f"{USER}/{CODE_SLUG}", f"{USER}/{CORPUS_SLUG}"],
                      "accelerator": "TpuV5E8" if a.require == "tpu" else a.require, "timeout_s": a.timeout_min * 60,
                      "sweep_args": args, "corpus_presente": (CORPUS_DIR / "meta.json").exists(), "privato": True}, indent=2))
    with tempfile.TemporaryDirectory() as t:
        write_kernel_dir(Path(t), args, a.require)
        print("notebook generato:", (Path(t) / f"{KERNEL_SLUG}.ipynb").stat().st_size, "byte")
    print("Niente è stato inviato a Kaggle.")
    return 0


def cmd_push(a):
    if not a.yes:
        raise SystemExit("rifiuto di avviare senza --yes (consuma quota TPU). Usa `plan`.")
    if not (CORPUS_DIR / "meta.json").exists():
        raise SystemExit(f"corpus assente in {CORPUS_DIR}: esegui prima `prepare`.")
    st = run("kernels", "status", f"{USER}/{KERNEL_SLUG}", check=False, quiet=True).stdout
    if any(w in st for w in ("RUNNING", "QUEUED")):
        raise SystemExit(f"il kernel è già attivo: {st.strip()}")
    with tempfile.TemporaryDirectory() as t:
        work = Path(t)
        code = work / "code"; pack_code(code); push_dataset(CODE_SLUG, code)
        push_dataset(CORPUS_SLUG, CORPUS_DIR)
        kd = work / "kernel"; write_kernel_dir(kd, sweep_args_from(a), a.require)
        acc = {"tpu": ["--accelerator", "TpuV5E8"], "gpu": ["--accelerator", "NvidiaTeslaT4"]}.get(a.require, [])
        if run("kernels", "push", "-p", str(kd), "-t", str(a.timeout_min * 60), *acc, check=False).returncode != 0:
            raise SystemExit("push del kernel fallito")
    print("kernel avviato. Segui con: status | logs -f", flush=True)
    return 0


def cmd_status(_):
    run("kernels", "status", f"{USER}/{KERNEL_SLUG}", check=False); return 0


def cmd_logs(a):
    return subprocess.call([kaggle_exe(), "kernels", "logs", f"{USER}/{KERNEL_SLUG}"] + (["-f"] if a.follow else []))


def cmd_pull(_):
    dest = ROOT / "runs" / KERNEL_SLUG / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    run("kernels", "output", f"{USER}/{KERNEL_SLUG}", "-p", str(dest), "-o", check=False)
    print(f"scaricato in {dest}"); return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    for k in ("beth", "sgym", "theia"):
        p.add_argument(f"--{k}")
    p.add_argument("--max-theia-events", type=int, default=6_000_000)
    for name in ("plan", "push"):
        p = sub.add_parser(name)
        p.add_argument("--total-min", type=float, default=450.0)
        p.add_argument("--timeout-min", type=int, default=540, help="limite duro del kernel (TPU: 9 h)")
        p.add_argument("--batch-size", type=int, default=128); p.add_argument("--max-epochs", type=float, default=20.0)
        p.add_argument("--only", nargs="*"); p.add_argument("--require", default="tpu", choices=["tpu", "gpu", "cpu", "any"])
        p.add_argument("--yes", action="store_true")
    sub.add_parser("status")
    p = sub.add_parser("logs"); p.add_argument("-f", "--follow", action="store_true")
    sub.add_parser("pull")
    a = ap.parse_args()
    return {"prepare": cmd_prepare, "plan": cmd_plan, "push": cmd_push, "status": cmd_status, "logs": cmd_logs,
            "pull": cmd_pull}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
