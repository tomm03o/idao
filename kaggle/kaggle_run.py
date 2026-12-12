"""Lancia i notebook dei Vel su Kaggle dalla propria macchina e ne riporta i risultati.

Prerequisiti (una volta): ``pip install kaggle`` e il token API in
``~/.kaggle/access_token`` (chmod 600) oppure in ``KAGGLE_API_TOKEN``.
Account Kaggle con telefono verificato (serve per internet e acceleratori nei notebook).

Cosa fa ``all``:

1. impacchetta lo stack dal commit corrente (``git archive``: vel-world, vel-mind,
   emergence_lab, kaggle/) in un dataset PRIVATO ``<utente>/vel-stack-code``
   (nuova versione se esiste già) e aspetta che sia pronto;
2. prepara il notebook del bersaglio (``notebooks/vel_<target>.ipynb``) con i
   parametri scelti e lo spinge come kernel PRIVATO con l'acceleratore giusto
   (``NvidiaTeslaT4`` = 2×T4; ``TpuV5E8``; ``TpuV6E8`` se disponibile);
3. segue lo stato (intervalli crescenti fino a 5 min), poi scarica l'output in
   ``kaggle_out/<target>/`` e stampa il riassunto (``summary.json``).

Il notebook T4 può usare il priore prodotto dal notebook TPU: ``--prior-from
<utente>/vel-tpu`` lo collega come input (``kernel_sources``).

Uso::

    python kaggle/kaggle_run.py all --target tpu --user <utente_kaggle>
    python kaggle/kaggle_run.py all --target t4 --user <utente_kaggle> --prior-from <utente_kaggle>/vel-tpu
    python kaggle/kaggle_run.py status --target tpu --user <utente_kaggle>
    python kaggle/kaggle_run.py pull --target tpu --user <utente_kaggle>
    python kaggle/kaggle_run.py all --target tpu-jax --user <utente_kaggle>      # vel-jax, 8 run x 5 bracci
    python kaggle/kaggle_run.py cleanup --target tpu-jax --user <utente_kaggle>  # cancella kernel e dataset

Con ``all`` il kernel e il dataset vengono cancellati da Kaggle dopo che l'output è stato
scaricato (``--keep`` per tenerli).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ACCEL = {"t4": "NvidiaTeslaT4", "tpu": "TpuV5E8", "tpu6": "TpuV6E8", "tpu-jax": "TpuV5E8", "t4-jax": "NvidiaTeslaT4"}
NOTEBOOK = {"t4": "vel_t4x2.ipynb", "tpu": "vel_tpu_v5e8.ipynb", "tpu6": "vel_tpu_v5e8.ipynb",
            "tpu-jax": "vel_jax_tpu.ipynb", "t4-jax": "vel_jax_t4.ipynb"}
# Slug dei kernel creati da questo script. ATTENZIONE: sullo stesso account esistono kernel di altri
# (es. Gemini: vel-jax-tpu, vel-phylo-ablation-t4); i nostri JAX usano il prefisso vel-jaxw-.
SLUG = {"t4": "vel-t4", "tpu": "vel-tpu", "tpu6": "vel-tpu", "tpu-jax": "vel-jaxw-tpu", "t4-jax": "vel-jaxw-t4"}
MARKER = "vel-claude-kaggle-run"   # scritto in ogni notebook che spingiamo
JAX_TARGETS = ("tpu-jax", "t4-jax")
DATASET_SLUG = "vel-stack-code"
PACKAGES = ("vel-world", "vel-mind", "emergence_lab", "vel-jax", "kaggle")


def sh(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=capture)
    if check and r.returncode != 0:
        if capture:
            print(r.stdout, r.stderr, sep="\n")
        raise SystemExit(f"comando fallito ({r.returncode}): {' '.join(cmd)}")
    return r


def kaggle(*args: str, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("kaggle")
    if exe is None:
        raise SystemExit("CLI kaggle non trovata: pip install kaggle")
    return sh([exe, *args], check=check, capture=capture)


def detect_user(explicit: str | None) -> str:
    if explicit:
        return explicit
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    for args in (("datasets", "list", "--mine", "--csv"), ("kernels", "list", "--mine", "--csv")):
        r = kaggle(*args, check=False)
        for line in r.stdout.splitlines()[1:]:
            ref = line.split(",")[0]
            if "/" in ref:
                return ref.split("/")[0]
    raise SystemExit("utente Kaggle non determinabile: passa --user <nome> (lo vedi nell'URL del profilo)")


# ------------------------------------------------------------------ dataset del codice
def build_code_archive(dest: Path) -> str:
    packed = HERE / "vel_stack.tar.gz"
    if not (REPO / ".git").exists() and packed.exists():
        # lanciato dallo zip (nessun repository): si usa l'archivio già pronto accanto allo script
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(packed, dest / "vel_stack.tar.gz")
        rev = (HERE / "REVISION").read_text().strip() if (HERE / "REVISION").exists() else "zip"
        (dest / "REVISION").write_text(rev + "\n")
        print(f"archivio dallo zip: commit {rev}", flush=True)
        return rev
    rev = sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture=True).stdout.strip()
    dirty = sh(["git", "-C", str(REPO), "status", "--porcelain", "--", *PACKAGES], capture=True).stdout.strip()
    if dirty:
        print("ATTENZIONE: modifiche non committate nei pacchetti; l'archivio usa il commit HEAD", rev, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    tar_path = dest / "vel_stack.tar.gz"
    sh(["git", "-C", str(REPO), "archive", "--format=tar.gz", "-o", str(tar_path), "HEAD", *PACKAGES])
    with tarfile.open(tar_path) as t:
        n = len(t.getnames())
    (dest / "REVISION").write_text(rev + "\n")
    print(f"archivio: {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB, {n} file, commit {rev})", flush=True)
    return rev


def push_dataset(user: str, rev: str, work: Path) -> str:
    ref = f"{user}/{DATASET_SLUG}"
    d = work / "dataset"
    build_code_archive(d)
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET_SLUG, "id": ref, "licenses": [{"name": "other"}]}, indent=2))
    exists = kaggle("datasets", "status", ref, check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(d), "-m", f"commit {rev}", "-q")
    else:
        kaggle("datasets", "create", "-p", str(d), "-q")  # privato di default
    t0 = time.time()
    while time.time() - t0 < 900:
        st = kaggle("datasets", "status", ref, check=False).stdout.strip().lower()
        if "ready" in st:
            print(f"dataset {ref} pronto", flush=True)
            return ref
        if "error" in st:
            raise SystemExit(f"dataset {ref} in errore: {st}")
        time.sleep(15)
    raise SystemExit(f"dataset {ref} non pronto dopo 15 min")


# ------------------------------------------------------------------ notebook
def prepare_notebook(target: str, params: dict, dest: Path) -> Path:
    src = HERE / "notebooks" / NOTEBOOK[target]
    nb = json.loads(src.read_text())
    nb = copy.deepcopy(nb)
    done = False
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "tags" in cell.get("metadata", {}) and "parameters" in cell["metadata"]["tags"]:
            lines = []
            for line in "".join(cell["source"]).splitlines():
                m = re.match(r"^([A-Z_]+)\s*=", line)
                if m and m.group(1) in params:
                    line = f"{m.group(1)} = {params[m.group(1)]!r}"
                lines.append(line)
            cell["source"] = [ln + "\n" for ln in lines]
            done = True
    if not done:
        raise SystemExit(f"cella 'parameters' non trovata in {src}")
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [f"<!-- {MARKER} -->\n"]})
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / NOTEBOOK[target]
    out.write_text(json.dumps(nb, indent=1))
    return out


def kernel_slug(target: str) -> str:
    return SLUG[target]


def kernel_exists(ref: str) -> bool:
    r = kaggle("kernels", "status", ref, check=False)
    txt = (r.stdout + r.stderr).lower()
    return r.returncode == 0 and "404" not in txt and "not found" not in txt


def kernel_is_ours(ref: str) -> bool:
    """Vero solo se il sorgente del kernel porta il nostro marcatore (o, per i kernel spinti prima
    del marcatore, la cella dei parametri di questo script). Nel dubbio: falso."""
    with tempfile.TemporaryDirectory() as tmp:
        r = kaggle("kernels", "pull", ref, "-p", tmp, check=False)
        if r.returncode != 0:
            return False
        for f in Path(tmp).iterdir():
            if f.suffix in (".ipynb", ".py"):
                txt = f.read_text(errors="ignore")
                if MARKER in txt or (re.search(r'TARGET = \\?"(t4|tpu|tpu6|tpu-jax|t4-jax)\\?"', txt)
                                     and "REVISION = " in txt and "BUDGET_H = " in txt):
                    return True
    return False


def dataset_is_ours(ref: str) -> bool:
    r = kaggle("datasets", "files", ref, check=False)
    return r.returncode == 0 and "vel_stack.tar.gz" in r.stdout and "REVISION" in r.stdout


def push_kernel(user: str, target: str, dataset: str, params: dict, prior_from: str | None, work: Path) -> str:
    d = work / "kernel"
    nb = prepare_notebook(target, params, d)
    ref = f"{user}/{kernel_slug(target)}"
    if kernel_exists(ref) and not kernel_is_ours(ref):
        raise SystemExit(f"RIFIUTATO: {ref} esiste ma non è stato creato da questo script: non lo sovrascrivo")
    meta = {
        "id": ref, "title": kernel_slug(target), "code_file": nb.name, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": target in ("t4", "t4-jax"),
        "enable_tpu": target.startswith("tpu"), "enable_internet": True,
        "dataset_sources": [dataset], "competition_sources": [], "kernel_sources": [prior_from] if prior_from else [],
        "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    r = kaggle("kernels", "push", "-p", str(d), "--accelerator", ACCEL[target], "-t", str(int(params["BUDGET_H"] * 3600 + 1800)),
               check=False)
    print(r.stdout, r.stderr, sep="\n", flush=True)
    if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
        raise SystemExit("push del kernel fallito (vedi sopra). Acceleratore non disponibile per l'account? quota esaurita?")
    return ref


def status(ref: str) -> str:
    r = kaggle("kernels", "status", ref, check=False)
    txt = (r.stdout + r.stderr).strip()
    m = re.search(r'status "?([A-Za-z_.]+)"?', txt)
    return (m.group(1) if m else txt).lower().replace("kernelworkerstatus.", "")


def wait(ref: str, max_h: float) -> str:
    t0, delay = time.time(), 60.0
    last = None
    while time.time() - t0 < max_h * 3600:
        s = status(ref)
        if s != last:
            print(f"[{time.strftime('%H:%M:%S')}] {ref}: {s}", flush=True)
            last = s
        if s in ("complete", "error", "cancelacknowledged", "cancelrequested"):
            return s
        time.sleep(delay)
        delay = min(300.0, delay * 1.5)
    return "timeout"


def pull(ref: str, target: str) -> Path:
    out = (REPO if (REPO / ".git").exists() else HERE) / "kaggle_out" / target
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", ref, "-p", str(out), "-o", capture=False, check=False)
    summ = next(iter(sorted(out.rglob("summary.json"), key=lambda p: len(p.parts))), None)
    if summ is None:
        print(f"summary.json non trovato in {out}: guarda il log del kernel ({out}/*.log)", flush=True)
        return out
    s = json.loads(summ.read_text())
    if s.get("target") in JAX_TARGETS:
        rep = next(iter(out.rglob("REPORT.md")), None)
        print("\n=== RIASSUNTO (vel-jax) ===", f"bench rc {s.get('rc_bench')}, esperimento rc {s.get('rc_exp')}")
        print(rep.read_text() if rep else "REPORT.md mancante")
        print(f"\nfile in {out}")
        return out
    sc = s.get("selfcheck") or {}
    print("\n=== RIASSUNTO ===")
    print("autoverifica:", "OK" if sc.get("ok") else sc.get("problems"), "| hardware:", json.dumps(sc.get("hardware", {}))[:400])
    if s.get("bench"):
        for e in s["bench"].get("engines", []):
            print("banco", e.get("base_url"), "rc", e.get("rc"))
    if s.get("phylo"):
        p = s["phylo"]
        print(f"pre-addestramento: {p.get('episodes')} episodi, {p.get('agent_steps')} decisioni, valutazione {json.dumps(p.get('eval'))}")
    for k in ("ablation", "system2"):
        if s.get(k):
            print(f"{k}: giorni {s[k].get('days')}, semi {s[k].get('seeds')}, rc {s[k].get('rc')}")
            for c in s[k].get("claims") or []:
                print("   claim:", json.dumps(c)[:300])
    print(f"\nfile in {out}")
    return out


def cleanup(user: str, ref: str, target: str, force: bool) -> int:
    """Cancella su Kaggle il kernel e il dataset del codice, ma solo dopo che l'output è sul disco
    (summary.json scaricato) oppure con `force` (comando esplicito `cleanup`). Non tocca altro."""
    out = (REPO if (REPO / ".git").exists() else HERE) / "kaggle_out" / target
    have = any(out.rglob("summary.json")) if out.exists() else False
    if not have and not force:
        print(f"output non scaricato in {out}: NON cancello {ref} (riprova `pull`, poi `cleanup`)", flush=True)
        return 1
    if status(ref) in ("running", "queued"):
        print(f"{ref} è ancora in esecuzione: la CLI non può fermarlo, lo cancello solo a fine run", flush=True)
        if not force:
            return 1
    rc = 0
    if not kernel_is_ours(ref):
        print(f"RIFIUTATO: {ref} non porta il nostro marcatore: non lo cancello", flush=True)
        return 1
    targets = [("kernels", ref)]
    # il dataset del codice è condiviso: lo si cancella solo se nessun altro nostro kernel lo sta usando
    others = [f"{user}/{SLUG[t]}" for t in SLUG if SLUG[t] != ref.split("/")[-1]]
    busy = [o for o in dict.fromkeys(others) if status(o) in ("running", "queued")]
    if busy:
        print(f"dataset {DATASET_SLUG} tenuto: in uso da {busy}", flush=True)
    elif not dataset_is_ours(f"{user}/{DATASET_SLUG}"):
        print(f"dataset {DATASET_SLUG}: non riconosciuto come nostro, non lo cancello", flush=True)
    else:
        targets.append(("datasets", f"{user}/{DATASET_SLUG}"))
    for what, name in targets:
        r = kaggle(what, "delete", name, "--yes", check=False)
        print(f"cancellato {what[:-1]} {name}" if r.returncode == 0 else f"{what} delete {name}: {r.stdout}{r.stderr}",
              flush=True)
        rc |= r.returncode
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kaggle_run", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["all", "push", "status", "wait", "pull", "dataset", "cleanup"])
    ap.add_argument("--target", choices=list(ACCEL), required=True)
    ap.add_argument("--user", default=None)
    ap.add_argument("--budget-h", type=float, default=None, help="default: 8.5 (TPU) / 11 (T4)")
    ap.add_argument("--model", default=None, help="modello HF del Sistema 2 (default: Qwen3-1.7B-Base su T4, Qwen3-8B-Base su TPU)")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="TPU: salta vLLM-TPU (solo CPU)")
    ap.add_argument("--prior-from", default=None, help="kernel il cui output contiene prior.pt (es. utente/vel-tpu)")
    ap.add_argument("--runs", type=int, default=8, help="tpu-jax: addestramenti indipendenti per braccio")
    ap.add_argument("--keep", action="store_true", help="non cancellare kernel e dataset dopo il pull riuscito")
    a = ap.parse_args(argv)
    user = detect_user(a.user)
    ref = f"{user}/{kernel_slug(a.target)}"
    if a.cmd == "status":
        print(status(ref))
        return 0
    if a.cmd == "wait":
        print(wait(ref, 13))
        return 0
    if a.cmd == "pull":
        pull(ref, a.target)
        return 0
    if a.cmd == "cleanup":
        return cleanup(user, ref, a.target, force=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if (REPO / ".git").exists():
            rev = sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture=True).stdout.strip()
        else:
            rev = (HERE / "REVISION").read_text().strip() if (HERE / "REVISION").exists() else "zip"
        ds = push_dataset(user, rev, work)
        if a.cmd == "dataset":
            return 0
        budget = a.budget_h or (11.0 if a.target == "t4" else 8.5)
        if a.target in JAX_TARGETS:
            budget = a.budget_h or (8.0 if a.target == "tpu-jax" else 11.0)
            params = {"TARGET": a.target, "BUDGET_H": budget, "RUNS": a.runs, "REVISION": rev}
        else:
            params = {"TARGET": "t4" if a.target == "t4" else "tpu", "BUDGET_H": budget, "MODEL": a.model,
                      "SEEDS": a.seeds or (8 if a.target == "t4" else 20), "NO_LLM": bool(a.no_llm), "REVISION": rev}
        push_kernel(user, a.target, ds, params, a.prior_from, work)
    if a.cmd == "push":
        print(f"spinto {ref}: segui con `status`/`wait`, poi `pull`")
        return 0
    s = wait(ref, budget + 1.5)
    print("stato finale:", s)
    pull(ref, a.target)
    if not a.keep and s in ("complete", "error"):
        cleanup(user, ref, a.target, force=False)
    return 0 if s == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
