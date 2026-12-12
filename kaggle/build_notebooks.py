"""Genera i notebook Kaggle (``vel_t4x2``, ``vel_tpu_v5e8`` e ``vel_jax_tpu`` in ``notebooks/``).

I notebook sono sottili: ogni cella chiama una fase di ``vel_kaggle.py`` e ne
mostra l'uscita in diretta. Una fase che fallisce NON solleva eccezioni (in un
commit run Kaggle un'eccezione ferma tutto il notebook e si perderebbero le fasi
successive e la raccolta): il codice di ritorno resta nei JSON delle fasi.

Rigenerare dopo ogni modifica: ``python kaggle/build_notebooks.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in text.strip().splitlines()]}


def code(text: str, tags: list[str] | None = None) -> dict:
    meta = {"tags": tags} if tags else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": [ln + "\n" for ln in text.strip().splitlines()]}


SETUP = r'''
import glob, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

OUT = Path("/kaggle/working/vel_results"); OUT.mkdir(parents=True, exist_ok=True)
os.environ["VEL_OUT"] = str(OUT)
os.environ["HF_HOME"] = "/tmp/hf"
SRC = Path("/tmp/vel_stack")

def _find_code():
    for hit in sorted(glob.glob("/kaggle/input/**/vel_stack.tar.gz", recursive=True)):
        return Path(hit)
    for hit in sorted(glob.glob("/kaggle/input/**/vel-mind", recursive=True)):
        return Path(hit).parent  # dataset già estratto da Kaggle
    raise RuntimeError("Codice non trovato: collega il dataset 'vel-stack-code' (Add Input) o usa kaggle_run.py")

code_src = _find_code()
shutil.rmtree(SRC, ignore_errors=True)
if code_src.is_file():
    with tarfile.open(code_src) as t:
        t.extractall(SRC, filter="data") if sys.version_info >= (3, 12) else t.extractall(SRC)
elif code_src.name == "vel_stack.tar.gz":  # Kaggle ha estratto l'archivio in una cartella con lo stesso nome
    shutil.copytree(code_src, SRC)
else:
    shutil.copytree(code_src, SRC)
VK = str(SRC / "kaggle" / "vel_kaggle.py")
rev = next(iter(glob.glob("/kaggle/input/**/REVISION", recursive=True)), None)
print("codice in", SRC, "| commit", Path(rev).read_text().strip() if rev else REVISION)

def vk(*args, background=False):
    """Esegue una fase di vel_kaggle.py mostrando l'uscita riga per riga; non solleva mai."""
    cmd = [sys.executable, "-u", VK, *[str(a) for a in args]]
    print("$", " ".join(cmd), flush=True)
    if background:
        log = open(OUT / f"bg_{args[0]}.log", "a")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print("in background, pid", p.pid, "log", log.name)
        return p
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"--> codice di ritorno {rc}", flush=True)
    return rc
'''

SUMMARY = r'''
s = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
print(json.dumps({k: s.get(k) for k in ("selfcheck", "serve", "phylo")}, indent=1, default=str)[:6000])
for k in ("ablation", "system2"):
    if s.get(k):
        print(f"\n== {k}: giorni {s[k].get('days')}, semi {s[k].get('seeds')}, rc {s[k].get('rc')}")
        for c in s[k].get("claims") or []:
            print("  ", json.dumps(c, default=str)[:400])
        rep = Path(s[k].get("report", ""))
        if rep.exists():
            print(rep.read_text()[:4000])
print("\nRisultati in", OUT, "(scaricabili dalla scheda Output o con kaggle_run.py pull)")
'''


def t4() -> dict:
    cells = [
        md("""
# Vel su Kaggle: 2×T4 (Sistema 2 servito con vLLM)

Cosa fa questo notebook, in ordine (budget unico, ogni fase si ferma in tempo):

1. **autoverifica**: hardware, installazione dello stack, test del nucleo e del mondo, secondi per giorno di mondo;
2. **servizio LLM**: vLLM in un venv separato, fp16 (le T4 non hanno bf16). Modelli fino a ~4B: un motore per GPU
   (data parallel, nessun NCCL su PCIe); oltre (es. AWQ 7-8B): tensor parallel su 2 GPU;
3. **banco**: richieste sagomate come quelle dei Vel (prefisso stabile + coda, regex vincolata), concorrenza 1-64;
4. **Sistema 2**: il LLM consiglia il nucleo; ablazioni a parità di costo (`llm` / `permuted` / `zeroed`), semi appaiati.
   Se tra gli input c'è un `prior.pt` (output del notebook TPU) il nucleo parte dal priore di specie;
5. **raccolta**: `summary.json`, rapporti, archivio leggero in `/kaggle/working/vel_results`.

Acceleratore: **GPU T4 x2**, Internet: **on**. Input: dataset `vel-stack-code` (lo carica `kaggle_run.py`).
"""),
        code('''
TARGET = "t4"
BUDGET_H = 11.0
MODEL = None        # None = Qwen/Qwen3-1.7B-Base; es. "Qwen/Qwen3-4B-Base" (DP) o un AWQ 7-8B (TP)
SEEDS = 8
NO_LLM = False
REVISION = "?"
''', tags=["parameters"]),
        code(SETUP),
        md("## 1. Autoverifica"),
        code('rc_check = vk("selfcheck", "--target", TARGET, "--budget-h", BUDGET_H)'),
        md("## 2. Servizio LLM (vLLM)"),
        code('rc_serve = vk("serve", *([] if MODEL is None else ["--model", MODEL])) if rc_check == 0 else 1'),
        md("## 3. Banco del Sistema 2"),
        code('rc_bench = vk("bench", "--concurrency", "1,8,32,64") if rc_serve == 0 else None'),
        md("## 4. Sistema 2 contro le ablazioni"),
        code('rc_s2 = vk("system2", "--frac", 0.85, "--seeds", min(SEEDS, 8)) if rc_serve == 0 else None\nvk("stop-serve")'),
        md("## 5. Ablazioni del nucleo con la CPU rimasta (solo se c'è un priore)"),
        code('''
prior = next(iter(glob.glob("/kaggle/input/**/prior.pt", recursive=True)), None)
rc_abl = vk("ablation", "--frac", 0.9, "--seeds", SEEDS, "--max-days", 120) if (prior and rc_check == 0) else None
print("priore:", prior)
'''),
        md("## 6. Raccolta"),
        code('vk("collect")'),
        code(SUMMARY),
    ]
    return nb(cells)


def tpu() -> dict:
    cells = [
        md("""
# Vel su Kaggle: TPU v5e-8 (224 core di host + 8 chip)

Primi principi: il mondo e il nucleo (rete da ~2e5 parametri) sono legati alla **CPU**; si scalano con i processi,
non sui chip. L'host ct5lp-hightpu-8t ha 224 vCPU e 384 GB (specifiche Google; l'autoverifica misura quelli veri).
I **chip TPU** servono al Sistema 2 (vLLM-TPU, modello 8B in tensor parallel).

1. **autoverifica**;
2. **vLLM-TPU in background** (installazione e compilazione si sovrappongono al pre-addestramento);
3. **pre-addestramento filogenetico**: centinaia di mondi per round, PPO locale, fusione FedAvg dei pesi;
   alla fine il test pulito priore contro pesi casuali su semi mai visti;
4. **ablazioni del nucleo**: priore, senza priore, senza pulsioni, canale muto, canale rimescolato, pesi fermi; 20 semi;
5. **banco + Sistema 2** sui chip (se vLLM-TPU è partito);
6. **raccolta**. Il `prior.pt` in output è l'input del notebook T4.

Acceleratore: **TPU v5e-8**, Internet: **on**. Input: dataset `vel-stack-code`.
"""),
        code('''
TARGET = "tpu"
BUDGET_H = 8.5
MODEL = None        # None = Qwen/Qwen3-8B-Base (tensor parallel 8)
SEEDS = 20
NO_LLM = False
REVISION = "?"
''', tags=["parameters"]),
        code(SETUP),
        md("## 1. Autoverifica"),
        code('rc_check = vk("selfcheck", "--target", TARGET, "--budget-h", BUDGET_H)'),
        md("## 2. vLLM-TPU in background"),
        code('''
serve_proc = None
if rc_check == 0 and not NO_LLM:
    serve_proc = vk("serve", *([] if MODEL is None else ["--model", MODEL]), background=True)
'''),
        md("## 3. Pre-addestramento filogenetico (tutti i core)"),
        code('rc_phylo = vk("phylo", "--frac", 0.45) if rc_check == 0 else None'),
        md("## 4. Ablazioni del nucleo"),
        code('rc_abl = vk("ablation", "--frac", 0.55, "--seeds", SEEDS) if rc_check == 0 else None'),
        md("## 5. Banco e Sistema 2 sui chip"),
        code('''
rc_s2 = None
if serve_proc is not None:
    try:
        serve_proc.wait(timeout=max(60, 3600))
    except subprocess.TimeoutExpired:
        print("vLLM-TPU non pronto entro 1 h: salto il Sistema 2")
    srv = json.loads((OUT / "serve.json").read_text()) if (OUT / "serve.json").exists() else {}
    print("serve:", srv)
    if srv.get("ok"):
        vk("bench", "--concurrency", "1,16,64,128")
        rc_s2 = vk("system2", "--frac", 0.9, "--seeds", 6)
    else:
        print((OUT / "bg_serve.log").read_text()[-4000:] if (OUT / "bg_serve.log").exists() else "")
    vk("stop-serve")
'''),
        md("## 6. Raccolta"),
        code('vk("collect")'),
        code(SUMMARY),
    ]
    return nb(cells)


JAX_SETUP = r'''
T_NB = time.time()

def sh(*cmd, env=None, timeout=None):
    """Esegue un comando mostrando l'uscita riga per riga; restituisce il codice (non solleva)."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait(timeout=timeout)
    print(f"--> codice di ritorno {rc}", flush=True)
    return rc

PROBE = ("import jax, json; d = jax.devices(); "
         "print('JAXINFO', json.dumps([d[0].platform, len(d), jax.__version__, str(getattr(d[0], 'device_kind', ''))]))")

def jax_info():
    # in un processo figlio: il kernel del notebook non deve aprire la TPU (libtpu la blocca per un solo processo)
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=900)
    for line in r.stdout.splitlines():
        if line.startswith("JAXINFO "):
            return json.loads(line[8:])
    print(r.stdout[-2000:], r.stderr[-3000:])
    return None

PLATFORM, MIN_DEV = ("tpu", 8) if REQUIRE == "tpu" else ("gpu", 2)
info = jax_info()
print("JAX prima dell'installazione:", info)
if not info or info[0] != PLATFORM or info[1] < MIN_DEV:
    sh(sys.executable, "-m", "pip", "install", "-q", "-U", "jax[tpu]" if PLATFORM == "tpu" else "jax[cuda12]")
    info = jax_info()
    print("JAX dopo l'installazione:", info)
# VERIFICA OBBLIGATORIA: senza l'acceleratore giusto il notebook si ferma qui (niente run silenziosi sulla CPU)
if not info or info[0] != PLATFORM or info[1] < MIN_DEV:
    (OUT / "summary.json").write_text(json.dumps({"target": TARGET, "aborted": f"{PLATFORM} x{MIN_DEV} non disponibile",
                                                  "jax": info}))
    raise SystemExit(f"INTERROTTO: serve {PLATFORM} x{MIN_DEV}, JAX vede {info}")
jver = info[2]
cons = Path("/tmp/jax_constraints.txt"); cons.write_text(f"jax=={jver}\n")
sh(sys.executable, "-m", "pip", "install", "-q", "flax", "optax", "scipy", "-c", cons)
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC / "vel-world", "-e", SRC / "vel-jax")
assert jax_info()[0] == PLATFORM, "l'installazione di flax/optax ha cambiato JAX"
'''


def jax_nb(target: str) -> dict:
    tpu = target == "tpu-jax"
    cells = [
        md("""
# Vel in JAX su {HW}: la comunicazione paga quando l'informazione è asimmetrica?

Mondo dei Vel (port JAX di vel-world, con depositi nascosti, sentinelle, caccia a tenaglia e cura ai parenti),
canale di campo e reti di lignaggio addestrate con PPO, **tutto dentro un solo `jit`** sugli acceleratori:
ogni dispositivo addestra run indipendenti (pmap), i mondi di ogni run vanno in parallelo (vmap).

1. **verifica dell'acceleratore** (obbligatoria: se JAX non lo vede il notebook si ferma) e installazione;
2. **banco** del solo mondo;
3. **esperimento**: 5 bracci × 8 run, stesso numero di aggiornamenti per braccio, affermazioni fissate in
   `claims.json` prima di addestrare;
4. **valutazione causale** su mondi mai visti (canale vero / azzerato / rimescolato, CIC, sonda del referente);
5. **report** (`REPORT.md`, `summary.json`). `kaggle_run.py` scarica l'output e poi cancella kernel e dataset.

Acceleratore: **{HW}**, Internet: **on**. Input: dataset `vel-stack-code`.
""".replace("{HW}", "TPU v5e-8" if tpu else "GPU T4 x2")),
        code(f'''
TARGET = "{target}"
REQUIRE = "{"tpu" if tpu else "gpu"}"
BUDGET_H = {8.0 if tpu else 11.0}
RUNS = 8
SEED = {0 if tpu else 1000}      # semi dei run diversi tra TPU e T4: repliche indipendenti
WORLDS = {32 if tpu else 8}       # T4: 4 run per GPU da 15 GB
ARMS = "field_asym,silent_asym,field_sym,scrambled_asym,field_asym_nokin"
EVAL_WORLDS = 16
EVAL_DAYS = 30
REVISION = "?"
''', tags=["parameters"]),
        code(SETUP),
        md("## 1. Verifica dell'acceleratore e installazione"),
        code(JAX_SETUP),
        md("## 2. Banco del mondo"),
        code('rc_bench = sh(sys.executable, "-m", "veljax.bench", "--require", REQUIRE, "--batch", 64, "--days", 2, "--cap", 128, timeout=3600)'),
        md("## 3-5. Esperimento, valutazione, report"),
        code('''
EXP = OUT / "exp"
left_h = BUDGET_H - 0.4 - (time.time() - T_NB) / 3600
rc_exp = sh(sys.executable, "-m", "veljax.experiment", "--out", EXP, "--require", REQUIRE, "--runs", RUNS,
            "--worlds", WORLDS, "--arms", ARMS, "--budget-h", round(left_h, 2), "--eval-worlds", EVAL_WORLDS,
            "--eval-days", EVAL_DAYS, "--seed", SEED)
'''),
        code('''
for f in ("REPORT.md",):
    p = EXP / f
    print(p.read_text() if p.exists() else f"{p} mancante")
summ = {"target": TARGET, "revision": REVISION, "rc_bench": rc_bench, "rc_exp": rc_exp,
        "experiment": json.loads((EXP / "summary.json").read_text()) if (EXP / "summary.json").exists() else None}
(OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
print("Risultati in", OUT)
'''),
    ]
    return nb(cells)


def nb(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    d = HERE / "notebooks"
    d.mkdir(exist_ok=True)
    (d / "vel_t4x2.ipynb").write_text(json.dumps(t4(), indent=1, ensure_ascii=False) + "\n")
    (d / "vel_tpu_v5e8.ipynb").write_text(json.dumps(tpu(), indent=1, ensure_ascii=False) + "\n")
    (d / "vel_jax_tpu.ipynb").write_text(json.dumps(jax_nb("tpu-jax"), indent=1, ensure_ascii=False) + "\n")
    (d / "vel_jax_t4.ipynb").write_text(json.dumps(jax_nb("t4-jax"), indent=1, ensure_ascii=False) + "\n")
    print("notebook scritti in", d)


if __name__ == "__main__":
    main()
