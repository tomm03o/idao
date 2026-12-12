"""Runtime dei Vel su Kaggle (2×T4 o TPU v5e-8): autoverifica, servizio LLM, banco,
pre-addestramento filogenetico, ablazioni, Sistema 2, raccolta.

Un solo file, chiamato dalle celle dei notebook (``kaggle/notebooks``) o da
``pipeline``. Ogni fase scrive ``<out>/<fase>.json`` con lo stato e i numeri;
le fasi successive leggono lo stato, non indovinano. Il tempo è un budget unico
(fissato da ``selfcheck``): ogni fase prende una frazione di ciò che resta e si
ferma in tempo, così un commit run da 12 h (T4) o 9 h (TPU) non viene ucciso a
metà senza risultati.

Dove va il calcolo (primi principi, misurato nel container):

* il mondo è numpy su CPU (~20 ms/tick con 24 agenti) e il nucleo è una rete da
  ~2e5 parametri: sono legati alla CPU, una GPU o un chip TPU non li accelera
  (il costo di lancio dei kernel supera il calcolo). Si scala con i PROCESSI:
  l'host TPU v5e-8 (ct5lp-hightpu-8t) ha 224 vCPU e 384 GB secondo Google;
  la macchina 2×T4 ne ha 4;
* il Sistema 2 (LLM) è dove servono gli acceleratori: vLLM su 2×T4 (fp16, le T4
  non hanno bf16; un motore per GPU per modelli fino a ~4B, tensor parallel
  oltre) e vLLM-TPU (``vllm-tpu``) sugli 8 chip v5e. vLLM gira in un venv
  separato per non toccare il torch del resto dello stack.

Fasi::

    python vel_kaggle.py selfcheck --target tpu --budget-h 8.5
    python vel_kaggle.py serve --target tpu            # in background, ritorna quando è pronto
    python vel_kaggle.py bench
    python vel_kaggle.py phylo --frac 0.5
    python vel_kaggle.py ablation --frac 0.6
    python vel_kaggle.py system2 --frac 0.9
    python vel_kaggle.py collect
    python vel_kaggle.py pipeline --target t4 --budget-h 11
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # cartella con vel-world/, vel-mind/, emergence_lab/
OUT = Path(os.environ.get("VEL_OUT", "/kaggle/working/vel_results" if Path("/kaggle/working").exists() else "vel_results"))
STATE = OUT / "state.json"
VLLM_ENV = Path(os.environ.get("VEL_VLLM_ENV", "/tmp/vllm-env"))
HF_HOME = os.environ.get("HF_HOME", "/tmp/hf")
RESERVE_S = 45 * 60  # metriche, rapporto e raccolta finali
T4_VLLM = os.environ.get("VEL_VLLM_SPEC", "vllm==0.30.0")  # versione verificata su 2×T4 Kaggle (ott. 2026)
TPU_VLLM = os.environ.get("VEL_VLLM_TPU_SPEC", "vllm-tpu")
DEFAULT_MODEL = {"t4": "Qwen/Qwen3-1.7B-Base", "tpu": "Qwen/Qwen3-8B-Base"}
PRIOR_NAME = "prior.pt"


# ------------------------------------------------------------------ utilità
def log(msg: str) -> None:
    print(f"[vel {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jdump(name: str, obj: Any) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, p)
    return p


def jload(name: str, default: Any = None) -> Any:
    p = OUT / name
    if not p.exists():
        return default
    return json.loads(p.read_text())


def state() -> dict[str, Any]:
    s = jload("state.json")
    if s is None:
        raise SystemExit("manca state.json: eseguire prima `selfcheck`")
    return s


def remaining_s() -> float:
    return float(state()["deadline"]) - time.time()


def stage_deadline(frac: float) -> float:
    """Ora unix entro cui la fase deve finire: ``frac`` del tempo rimasto al netto della riserva."""
    rem = remaining_s() - RESERVE_S
    if rem <= 60:
        raise SystemExit(f"budget esaurito (restano {remaining_s() / 60:.0f} min, riserva {RESERVE_S / 60:.0f})")
    return time.time() + max(60.0, frac * rem)


def run(cmd: list[str], env: Mapping[str, str] | None = None, check: bool = True, log_to: Path | None = None,
        timeout: float | None = None, cwd: Path | None = None) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    e = {**os.environ, **(env or {})}
    if log_to is not None:
        log_to.parent.mkdir(parents=True, exist_ok=True)
        with open(log_to, "a") as fh:
            p = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd)
            assert p.stdout is not None
            t0 = time.time()
            for line in p.stdout:
                fh.write(line)
                fh.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                if timeout is not None and time.time() - t0 > timeout:
                    p.kill()
                    break
            rc = p.wait()
    else:
        rc = subprocess.run(cmd, env=e, timeout=timeout, cwd=cwd).returncode
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def mem_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def gpus() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            res.append({"name": parts[0], "mem_mb": int(float(parts[1])), "cc": parts[2] if len(parts) > 2 else None})
    return res


def tpu_info() -> dict[str, Any]:
    devs = sorted(glob.glob("/dev/accel*")) + sorted(glob.glob("/dev/vfio/[0-9]*"))
    return {"devices": devs, "n": len(devs), "type": os.environ.get("TPU_ACCELERATOR_TYPE") or os.environ.get("TPU_NAME")}


def find_input(name: str) -> Path | None:
    """Cerca un file tra gli input del notebook (dataset / output di altri notebook)."""
    for base in ("/kaggle/input", str(OUT)):
        hits = sorted(glob.glob(f"{base}/**/{name}", recursive=True))
        if hits:
            return Path(hits[0])
    return None


def pip(*args: str, py: str | None = None) -> None:
    run([py or sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *args])


def wilcoxon_paired(a: list[float], b: list[float]) -> dict[str, Any]:
    import numpy as np

    d = np.asarray(a, float) - np.asarray(b, float)
    out: dict[str, Any] = {"n": int(len(d)), "mean_diff": float(d.mean()) if len(d) else None,
                           "median_diff": float(np.median(d)) if len(d) else None}
    if len(d) >= 6 and np.any(d != 0):
        from scipy.stats import wilcoxon

        r = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        out["p"] = float(r.pvalue)
    return out


# ------------------------------------------------------------------ autoverifica
def cmd_selfcheck(a: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prev = jload("state.json")
    st = prev if (prev and not a.reset_clock) else {"start": t0, "deadline": t0 + a.budget_h * 3600}
    st.update(target=a.target, budget_h=a.budget_h if not prev or a.reset_clock else st.get("budget_h"))
    jdump("state.json", st)
    hw = {"cpus": cpus(), "mem_avail_gb": round(mem_gb(), 1), "gpus": gpus(), "tpu": tpu_info(),
          "python": sys.version.split()[0], "disk_working_gb": round(shutil.disk_usage(str(OUT)).free / 1e9, 1),
          "disk_tmp_gb": round(shutil.disk_usage("/tmp").free / 1e9, 1), "root": str(ROOT)}
    log(f"hardware: {json.dumps(hw)}")
    problems: list[str] = []
    # l'hardware sbagliato blocca solo le fasi che ne hanno bisogno (serve fallisce da sé): le
    # fasi su CPU restano utili, e un nome di dispositivo diverso non deve fermare il notebook
    warnings: list[str] = []
    if a.target == "t4" and len(hw["gpus"]) < 2:
        warnings.append(f"attese 2 GPU T4, trovate {len(hw['gpus'])}: acceleratore 'GPU T4 x2' non attivo?")
    if a.target == "tpu" and hw["tpu"]["n"] == 0:
        warnings.append("nessun dispositivo TPU in /dev/accel* o /dev/vfio: acceleratore TPU non attivo?")
    for w_ in warnings:
        log("AVVISO: " + w_)
    # --- installazione dello stack (torch del sistema; CPU wheel se manca)
    try:
        import torch  # noqa: F401
        torch_v = torch.__version__
    except ImportError:
        pip("torch", "--index-url", "https://download.pytorch.org/whl/cpu")
        import torch  # noqa: F401
        torch_v = torch.__version__
    need = ["numpy", "scipy", "scikit-learn", "networkx", "PyYAML", "pytest", "regex", "matplotlib"]
    pip(*need)
    try:
        import transformers  # noqa: F401
    except ImportError:
        pip("transformers>=4.44", "tokenizers", "safetensors")
    pip("--no-deps", "-e", str(ROOT / "vel-world"), "-e", str(ROOT / "vel-mind"), "-e", str(ROOT / "emergence_lab"))
    # i pacchetti -e appena installati non sono sul sys.path di questo processo: i test e le
    # fasi successive girano in sottoprocessi, che li vedono
    tests = [str(ROOT / "vel-mind/tests" / t) for t in ("test_core.py", "test_core_phylo.py", "test_core_advisor.py")]
    rc_core = run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests], check=False,
                  log_to=OUT / "logs/selfcheck_tests.log", cwd=ROOT / "vel-mind")
    rc_world = run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"], check=False,
                   log_to=OUT / "logs/selfcheck_tests.log", cwd=ROOT / "vel-world")
    if rc_core != 0:
        problems.append("test del nucleo falliti (logs/selfcheck_tests.log)")
    if rc_world != 0:
        problems.append("test del mondo falliti (logs/selfcheck_tests.log)")
    # --- micro-benchmark: secondi per giorno di mondo, un processo, due configurazioni reali
    probe = (
        "import time,json,velmind.habitat as H\n"
        "res={}\n"
        "for name,mind in (('species',{'share':'species','train_every':256,'log_utterances':False}),"
        "('lineage',{'listen_trial_every':16,'self_pred_every':64})):\n"
        "    w,m,T=H.build({'world':'vel','seed':11,'days':3,'mind':{'torch_threads':1,**mind}})\n"
        "    t=time.time()\n"
        "    for _ in range(T): m.tick()\n"
        "    res[name]=(time.time()-t)/3\n"
        "print('PROBE',json.dumps(res))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    s_per_day: dict[str, float] = {}
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            s_per_day = json.loads(line[6:])
    if not s_per_day:
        problems.append("micro-benchmark fallito: " + out.stderr[-800:])
    rep = {"ok": not problems, "problems": problems, "warnings": warnings, "hardware": hw, "torch": torch_v,
           "tests": {"core": rc_core, "world": rc_world}, "s_per_world_day": s_per_day,
           "elapsed_s": round(time.time() - t0, 1)}
    jdump("selfcheck.json", rep)
    log(("AUTOVERIFICA OK " if rep["ok"] else "AUTOVERIFICA CON PROBLEMI ") + json.dumps(problems))
    return 0 if rep["ok"] else 1


def require_selfcheck(force: bool) -> dict[str, Any]:
    sc = jload("selfcheck.json")
    if sc is None:
        raise SystemExit("eseguire prima `selfcheck`")
    if not sc.get("ok") and not force:
        raise SystemExit(f"autoverifica non superata: {sc.get('problems')} (usa --force per procedere comunque)")
    return sc


def worker_count(reserve: int, per_worker_gb: float = 0.8, cap: int | None = None) -> int:
    n = max(1, cpus() - reserve)
    n = min(n, max(1, int(mem_gb() / per_worker_gb)))
    return min(n, cap) if cap else n


# ------------------------------------------------------------------ servizio LLM (vLLM)
def _ensure_vllm(target: str) -> Path:
    py = VLLM_ENV / "bin/python"
    if py.exists():
        r = subprocess.run([str(py), "-c", "import vllm,sys;print(vllm.__version__)"], capture_output=True, text=True)
        if r.returncode == 0:
            log(f"vLLM già presente nel venv: {r.stdout.strip()}")
            return py
    run([sys.executable, "-m", "venv", str(VLLM_ENV)])
    pip("--upgrade", "pip", "uv", py=str(py))
    spec = TPU_VLLM if target == "tpu" else T4_VLLM
    # uv risolve molto più in fretta di pip le dipendenze di vLLM
    run([str(VLLM_ENV / "bin/uv"), "pip", "install", "--python", str(py), spec], log_to=OUT / "logs/vllm_install.log")
    return py


def _model_size_b(model: str) -> float:
    import re

    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model.replace("-", " "))
    return float(m.group(1)) if m else 8.0


def _wait_ready(url: str, timeout_s: float, procs: list[subprocess.Popen]) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if any(p.poll() is not None for p in procs):
            return False
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(10)
    return False


def cmd_serve(a: argparse.Namespace) -> int:
    require_selfcheck(a.force)
    target = a.target or state()["target"]
    model = a.model or DEFAULT_MODEL[target]
    py = _ensure_vllm(target)
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": HF_HOME, "VLLM_LOGGING_LEVEL": "INFO", "TOKENIZERS_PARALLELISM": "false"}
    engines: list[dict[str, Any]] = []
    if target == "t4":
        ng = len(gpus())
        mode = a.mode
        if mode == "auto":
            # misurato da altri su 2×T4 (Qwen2.5-7B-AWQ): TP=2 3,41 req/s contro DP 2,99 a 32 concorrenti;
            # per modelli che stanno su una T4 in fp16 (≤ ~4B) due motori indipendenti evitano NCCL su PCIe
            mode = "dp" if (_model_size_b(model) <= 4.0 and "awq" not in model.lower()) else "tp"
        common = ["--dtype", "half", "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", str(a.gpu_util),
                  "--max-num-seqs", str(a.max_num_seqs)]  # prefix cache: attiva di default nel motore V1
        if "awq" in model.lower():
            common += ["--quantization", "awq"]
        if mode == "dp":
            for g in range(max(1, ng)):
                engines.append({"port": 8001 + g, "env": {"CUDA_VISIBLE_DEVICES": str(g)}, "args": ["--tensor-parallel-size", "1"]})
        else:
            engines.append({"port": 8001, "env": {"CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in range(ng))},
                            "args": ["--tensor-parallel-size", str(max(1, ng))]})
    else:
        mode = "tp"
        tp = a.tp or (8 if _model_size_b(model) > 4 else 4)
        common = ["--max-model-len", str(a.max_model_len), "--max-num-seqs", str(a.max_num_seqs)]
        engines.append({"port": 8001, "env": {}, "args": ["--tensor-parallel-size", str(tp)]})
    procs: list[subprocess.Popen] = []
    pids = []
    for k, e in enumerate(engines):
        cmd = [str(py), "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--host", "127.0.0.1",
               "--port", str(e["port"]), "--download-dir", HF_HOME, *common, *e["args"]]
        log("$ " + " ".join(cmd))
        fh = open(logs / f"vllm_{k}.log", "a")
        p = subprocess.Popen(cmd, env={**env, **e["env"]}, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(p)
        pids.append(p.pid)
    urls = [f"http://127.0.0.1:{e['port']}" for e in engines]
    ok = all(_wait_ready(u, a.ready_timeout, procs) for u in urls)
    rep = {"ok": ok, "target": target, "model": model, "mode": mode, "base_urls": urls, "pids": pids,
           "vllm_spec": TPU_VLLM if target == "tpu" else T4_VLLM}
    jdump("serve.json", rep)
    if not ok:
        log("vLLM non è partito: ultime righe dei log")
        for k in range(len(engines)):
            lines = (logs / f"vllm_{k}.log").read_text(errors="replace").splitlines()[-40:]
            print("\n".join(lines))
        _kill(pids)
        return 1
    log(f"vLLM pronto: {urls} ({mode}, {model})")
    return 0


def _kill(pids: Iterable[int]) -> None:
    for pid in pids:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            time.sleep(5 if sig == signal.SIGTERM else 0)


def cmd_stop_serve(a: argparse.Namespace) -> int:
    s = jload("serve.json") or {}
    _kill(s.get("pids", []))
    log("motori vLLM fermati")
    return 0


# ------------------------------------------------------------------ banco del Sistema 2
def cmd_bench(a: argparse.Namespace) -> int:
    s = jload("serve.json")
    if not s or not s.get("ok"):
        raise SystemExit("nessun motore vLLM attivo (fase `serve`)")
    rows = []
    for k, u in enumerate(s["base_urls"]):
        out = OUT / f"bench_{k}.json"
        rc = run([sys.executable, "-m", "velmind.bench", "--base-url", u, "--model", s["model"],
                  "--concurrency", a.concurrency, "--shared-prefix-tokens", "600", "--tail-tokens", "80",
                  "--max-tokens", "24", "--constraint", "regex", "--k", "16", "--ticks-per-sec", "4",
                  "--json-out", str(out)], check=False, log_to=OUT / "logs/bench.log", timeout=3600)
        rows.append({"base_url": u, "rc": rc, "result": json.loads(out.read_text()) if out.exists() else None})
    jdump("bench.json", {"model": s["model"], "mode": s["mode"], "engines": rows})
    return 0 if all(r["rc"] == 0 for r in rows) else 1


# ------------------------------------------------------------------ pre-addestramento filogenetico
def _phylo_curve(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def cmd_phylo(a: argparse.Namespace) -> int:
    sc = require_selfcheck(a.force)
    deadline = stage_deadline(a.frac)
    reserve = 2 if state()["target"] == "t4" else 4
    W = a.workers or worker_count(reserve, cap=a.max_workers)
    spd = float(sc["s_per_world_day"].get("species", 2.5))
    # la valutazione finale (priore contro pesi casuali, semi mai visti) prende ~2 episodi a pesi fermi
    eval_s = 2 * a.days * spd * 1.3 + 120
    train_deadline = deadline - eval_s
    out = OUT / "phylo"
    out.mkdir(parents=True, exist_ok=True)
    args = ["--out", str(out / "train"), "--days", str(a.days), "--seed", str(a.seed), "--deadline", f"{train_deadline:.0f}"]
    if W > 1:
        args += ["--workers", str(W), "--rounds", "100000"]
    else:
        args += ["--episodes", "100000"]
    if (out / "train/prior.pt").exists():
        args += ["--resume"]
    log(f"pre-addestramento: {W} worker, {a.days} giorni/episodio, fino a {time.strftime('%H:%M', time.localtime(train_deadline))}")
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    run([sys.executable, "-m", "velmind.phylo", *args], env=env, log_to=OUT / "logs/phylo.log")
    prior = out / "train/prior.pt"
    rep: dict[str, Any] = {"workers": W, "days": a.days, "seed": a.seed}
    curve = _phylo_curve(out / "train/curve.jsonl")
    rep["episodes"] = len(curve)
    rep["agent_steps"] = int(sum(r.get("agent_steps", 0) for r in curve))
    by_round: dict[int, list[dict[str, Any]]] = {}
    for r in curve:
        by_round.setdefault(int(r.get("round", r.get("episode", 0))), []).append(r)
    rep["curve"] = [{"round": k, "agent_days": sum(x["agent_days"] for x in v) / len(v),
                     "births": sum(x["births"] for x in v) / len(v),
                     "conceptions": sum(x["drives"].get("conceptions", 0) for x in v) / len(v),
                     "violence": sum(x["death_causes"].get("violence", 0) for x in v) / len(v)}
                    for k, v in sorted(by_round.items())]
    if prior.exists():
        shutil.copy2(prior, OUT / PRIOR_NAME)
        # test pulito: stessi semi MAI visti, pesi fermi, priore contro inizializzazione casuale
        ne = max(W, 8)
        ev_seed = 900_000 + a.seed
        ev = {}
        for name, extra in (("prior", ["--init", str(prior)]), ("random", [])):
            d = out / f"eval_{name}"
            shutil.rmtree(d, ignore_errors=True)
            ea = ["--out", str(d), "--days", str(a.days), "--seed", str(ev_seed), "--no-learn", *extra]
            ea += ["--workers", str(min(W, ne)), "--rounds", str(math.ceil(ne / max(1, min(W, ne))))] if W > 1 else ["--episodes", str(ne)]
            run([sys.executable, "-m", "velmind.phylo", *ea], env=env, log_to=OUT / "logs/phylo.log")
            ev[name] = {int(r["seed"]): r for r in _phylo_curve(d / "curve.jsonl")}
        seeds = sorted(set(ev["prior"]) & set(ev["random"]))
        rep["eval"] = {"seeds": seeds}
        for metric in ("agent_days", "births"):
            rep["eval"][metric] = wilcoxon_paired([ev["prior"][s][metric] for s in seeds], [ev["random"][s][metric] for s in seeds])
        rep["prior"] = str(OUT / PRIOR_NAME)
    jdump("phylo.json", rep)
    log(f"pre-addestramento: {rep['episodes']} episodi, {rep['agent_steps']} decisioni; valutazione {json.dumps(rep.get('eval', {}))}")
    return 0


def resolve_prior(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    p = OUT / PRIOR_NAME
    if p.exists():
        return str(p)
    q = find_input(PRIOR_NAME)
    return str(q) if q else None


# ------------------------------------------------------------------ esperimenti (emergence_lab)
def _yaml_dump(obj: Any, path: Path) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True))


def _fit_days(budget_s: float, n_runs: int, workers: int, s_per_day: float, overhead: float, lo: int, hi: int) -> int:
    waves = math.ceil(n_runs / max(1, workers))
    d = int(budget_s / max(1e-9, waves * s_per_day * overhead))
    return max(lo, min(hi, d))


def _emergence(cfg: Path, workers: int) -> dict[str, Any]:
    root = OUT / "runs"
    rc_run = run([sys.executable, "-m", "emergence.cli", "run", str(cfg), "--root", str(root), "--workers", str(workers)],
                 check=False, log_to=OUT / f"logs/{cfg.stem}.log")
    rc_m = run([sys.executable, "-m", "emergence.cli", "metrics", str(cfg), "--root", str(root), "--workers", str(workers)],
               check=False, log_to=OUT / f"logs/{cfg.stem}.log")
    rc_r = run([sys.executable, "-m", "emergence.cli", "report", str(cfg), "--root", str(root)], check=False,
               log_to=OUT / f"logs/{cfg.stem}.log")
    import yaml

    name = yaml.safe_load(cfg.read_text())["experiment"]
    an = root / name / "analysis.json"
    return {"rc": {"run": rc_run, "metrics": rc_m, "report": rc_r}, "report": str(root / name / "report.md"),
            "analysis": json.loads(an.read_text()) if an.exists() else None}


def cmd_ablation(a: argparse.Namespace) -> int:
    sc = require_selfcheck(a.force)
    deadline = stage_deadline(a.frac)
    prior = resolve_prior(a.prior)
    W = a.workers or worker_count(2 if state()["target"] == "t4" else 4, per_worker_gb=1.2, cap=a.max_workers)
    base_mind: dict[str, Any] = {"torch_threads": 1, "listen_trial_every": 16, "self_pred_every": 64, "snapshot_every": 256}
    conds: dict[str, Any] = {}
    claims = []
    if prior:
        base_mind["prior"] = prior
        conds = {
            "core": {},
            "no_prior": {"params": {"mind": {"prior": None}}},
            "no_drives": {"params": {"mind": {"drives": None}}},
            "no_kin": {"params": {"mind": {"kin_weight": 0.0}}},
            "silent": {"params": {"mind": {"channel_control": "silent"}}},
            "scrambled": {"params": {"mind": {"channel_control": "scrambled"}}},
            "frozen": {"params": {"mind": {"learn": False}}},
        }
        claims.append({"name": "il priore di specie migliora la sopravvivenza", "metric": "viab.n_alive_mean",
                       "condition": "core", "ablations": ["no_prior"]})
    else:
        conds = {"core": {}, "no_drives": {"params": {"mind": {"drives": None}}},
                 "no_kin": {"params": {"mind": {"kin_weight": 0.0}}},
                 "silent": {"params": {"mind": {"channel_control": "silent"}}},
                 "scrambled": {"params": {"mind": {"channel_control": "scrambled"}}},
                 "frozen": {"params": {"mind": {"learn": False}}}}
    claims += [
        {"name": "le pulsioni innate fanno nascere figli", "metric": "viab.births_per_death", "condition": "core", "ablations": ["no_drives"]},
        {"name": "la fitness inclusiva riduce la violenza tra conspecifici", "metric": "viab.cause_share.violence",
         "condition": "core", "ablations": ["no_kin"]},
        {"name": "il sonno (PPO) migliora la sopravvivenza", "metric": "viab.n_alive_mean", "condition": "core", "ablations": ["frozen"]},
        {"name": "il campo e' un canale causale", "metric": "lang.cic", "condition": "core", "ablations": ["silent", "scrambled"]},
    ]
    n_runs = len(conds) * a.seeds
    spd = float(sc["s_per_world_day"].get("lineage", 3.0))
    days = a.days or _fit_days(deadline - time.time() - 900, n_runs, W, spd, 1.6, lo=30, hi=a.max_days)
    cfg = {
        "experiment": "kaggle_core_ablation", "phase": 3,
        "description": "Nucleo v2 con priore di specie e pulsioni innate contro le ablazioni, semi appaiati.",
        "world": {"adapter": "velmind.habitat:run",
                  "params": {"world": "vel", "days": int(days), "progress_every": 6400, "mind": base_mind}},
        "seeds": {"base": 20261212, "n": int(a.seeds)}, "control": "core", "conditions": conds,
        "execution": {"workers": int(W), "resume": True, "validate": True,
                      "timeout_s": int(max(600, 3 * days * spd * 1.6))},
        "stop": {"extinction": True},
        "metrics": {"families": ["viab", "welfare.pain", "lang.channel", "lang.structure", "lang.info", "coop.tasks",
                                 "coop.network", "dol.index", "disc.laws", "self.model"]},
        "claims": claims,
        "exit_criteria": [{"name": "popolazione_vitale", "metric": "viab.extinct", "condition": "core", "op": "==",
                           "value": 0, "fraction_of_seeds": 0.75}],
    }
    path = OUT / "configs/kaggle_core_ablation.yaml"
    _yaml_dump(cfg, path)
    log(f"ablazioni: {len(conds)} condizioni × {a.seeds} semi, {days} giorni, {W} worker, priore={'sì' if prior else 'no'}")
    res = _emergence(path, W)
    jdump("ablation.json", {"config": str(path), "days": days, "seeds": a.seeds, "workers": W, "prior": prior, **res})
    return 0 if res["rc"]["run"] == 0 else 1


def cmd_system2(a: argparse.Namespace) -> int:
    sc = require_selfcheck(a.force)
    s = jload("serve.json")
    if not s or not s.get("ok"):
        raise SystemExit("nessun motore vLLM attivo (fase `serve`)")
    deadline = stage_deadline(a.frac)
    prior = resolve_prior(a.prior)
    tgt = state()["target"]
    W = a.workers or (3 if tgt == "t4" else worker_count(6, per_worker_gb=1.5, cap=3 * a.seeds + a.seeds))
    mind: dict[str, Any] = {"torch_threads": 1, "listen_trial_every": 16, "self_pred_every": 64}
    if prior:
        mind["prior"] = prior
    adv = {"kind": "llm", "backend": "openai", "base_url": s["base_urls"], "model": s["model"],
           "k_min": a.k_min, "k_max": a.k_max, "max_context_tokens": 1536, "temperature": 0.8}
    # sonda di 1 giorno per misurare i secondi per giorno con il LLM nel ciclo
    probe = (
        "import time,json,velmind.habitat as H\n"
        f"w,m,T=H.build({{'world':'vel','seed':5,'days':1,'mind':{json.dumps(mind)},'advisor':{json.dumps(adv)}}})\n"
        "t=time.time()\n"
        "for _ in range(T): m.tick()\n"
        "st=m.advisor.stats() if hasattr(m.advisor,'stats') else {}\n"
        "print('PROBE',json.dumps({'s_per_day':time.time()-t,'advisor':st},default=str))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    pr = None
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            pr = json.loads(line[6:])
    if pr is None:
        jdump("system2.json", {"ok": False, "error": "sonda fallita", "stderr": out.stderr[-3000:]})
        log("sonda del Sistema 2 fallita:\n" + out.stderr[-3000:])
        return 1
    log(f"sonda Sistema 2: {pr['s_per_day']:.1f} s/giorno, advisor {json.dumps(pr['advisor'])}")
    conds = {"llm": {}, "permuted": {"params": {"mind": {"advice_control": "permuted"}}},
             "zeroed": {"params": {"mind": {"advice_control": "zeroed"}}}}
    # il carico sul LLM cresce coi run paralleli: margine 2× sulla sonda (fatta da sola)
    days = a.days or _fit_days(deadline - time.time() - 600, len(conds) * a.seeds, W, pr["s_per_day"], 2.0, lo=10, hi=a.max_days)
    cfg = {
        "experiment": "kaggle_system2", "phase": 3,
        "description": f"Sistema 2 ({s['model']}, vLLM {s['mode']}) che consiglia il nucleo; ablazioni a parità di costo.",
        "world": {"adapter": "velmind.habitat:run",
                  "params": {"world": "vel", "days": int(days), "progress_every": 640, "mind": mind, "advisor": adv}},
        "seeds": {"base": 20261212, "n": int(a.seeds)}, "control": "llm", "conditions": conds,
        "execution": {"workers": int(W), "resume": True, "validate": True,
                      "timeout_s": int(max(900, 4 * days * pr["s_per_day"]))},
        "stop": {"extinction": True},
        "metrics": {"families": ["viab", "welfare.pain", "lang.channel", "lang.info", "coop.tasks", "dol.index", "self.model"]},
        "claims": [{"name": "il consiglio del LLM e' causale", "metric": "viab.n_alive_mean", "condition": "llm",
                    "ablations": ["permuted", "zeroed"]}],
    }
    path = OUT / "configs/kaggle_system2.yaml"
    _yaml_dump(cfg, path)
    log(f"Sistema 2: 3 condizioni × {a.seeds} semi, {days} giorni, {W} worker")
    res = _emergence(path, W)
    jdump("system2.json", {"ok": res["rc"]["run"] == 0, "config": str(path), "days": days, "seeds": a.seeds, "workers": W,
                           "probe": pr, "model": s["model"], "mode": s["mode"], "prior": prior, **res})
    return 0 if res["rc"]["run"] == 0 else 1


# ------------------------------------------------------------------ raccolta
def _claims(an: Mapping[str, Any] | None) -> Any:
    if not an:
        return None
    return an.get("claims") or an.get("reference")


def cmd_collect(a: argparse.Namespace) -> int:
    summ = {"state": jload("state.json"), "selfcheck": jload("selfcheck.json"), "serve": jload("serve.json"),
            "bench": jload("bench.json"), "phylo": jload("phylo.json")}
    for k in ("ablation", "system2"):
        d = jload(f"{k}.json")
        if d:
            summ[k] = {kk: v for kk, v in d.items() if kk != "analysis"}
            summ[k]["claims"] = _claims(d.get("analysis"))
    summ["finished"] = time.time()
    jdump("summary.json", summ)
    # archivio leggero: tutto tranne i flussi grezzi di eventi e gli array (restano in runs/ se c'è spazio)
    light = OUT / "vel_results_light.tar.gz"
    with tarfile.open(light, "w:gz") as tar:
        for p in sorted(OUT.rglob("*")):
            if p.is_dir() or p == light or p.suffix in (".tmp",):
                continue
            rel = p.relative_to(OUT)
            heavy = p.suffix in (".npy", ".npz") or p.name.startswith("events") or (p.suffix == ".jsonl" and p.stat().st_size > 20e6)
            if heavy or p.name == PRIOR_NAME and rel.parts[0] != PRIOR_NAME:
                continue
            tar.add(p, arcname=str(rel))
    log(f"raccolta: {OUT / 'summary.json'} e {light} ({light.stat().st_size / 1e6:.1f} MB)")
    if not a.keep_raw:
        free = shutil.disk_usage(str(OUT)).free / 1e9
        size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e9
        if size > 15:
            log(f"output {size:.1f} GB > 15 GB (limite Kaggle ~20 GB): rimuovo gli eventi grezzi da runs/")
            for p in (OUT / "runs").rglob("events*"):
                p.unlink(missing_ok=True)
        log(f"spazio libero in output: {free:.1f} GB")
    return 0


# ------------------------------------------------------------------ pipeline
def cmd_pipeline(a: argparse.Namespace) -> int:
    ns = argparse.Namespace
    rc = cmd_selfcheck(ns(target=a.target, budget_h=a.budget_h, reset_clock=False))
    if rc != 0 and not a.force:
        log("autoverifica fallita: mi fermo (vedi selfcheck.json); --force per procedere")
        cmd_collect(ns(keep_raw=False))
        return rc
    results: dict[str, int] = {}

    def stage(name: str, fn, **kw) -> None:
        try:
            results[name] = fn(ns(force=a.force, **kw))
        except SystemExit as e:
            log(f"fase {name} saltata: {e}")
            results[name] = 2
        except Exception as e:  # una fase rotta non deve buttare le altre
            log(f"fase {name} fallita: {type(e).__name__}: {e}")
            results[name] = 1

    serve_kw = dict(target=a.target, model=a.model, mode="auto", tp=None, max_model_len=4096, gpu_util=0.88,
                    max_num_seqs=64, ready_timeout=2400)
    if a.target == "tpu":
        stage("phylo", cmd_phylo, frac=0.45, workers=None, max_workers=None, days=a.phylo_days, seed=1000)
        stage("ablation", cmd_ablation, frac=0.6, workers=None, max_workers=None, prior=None, seeds=a.seeds,
              days=None, max_days=240)
        if not a.no_llm:
            stage("serve", cmd_serve, **serve_kw)
            if results.get("serve") == 0:
                stage("bench", cmd_bench, concurrency="1,16,64,128")
                stage("system2", cmd_system2, frac=0.9, workers=None, prior=None, seeds=6, days=None, max_days=60,
                      k_min=16, k_max=64)
                cmd_stop_serve(ns())
    else:
        stage("serve", cmd_serve, **serve_kw)
        if results.get("serve") == 0:
            stage("bench", cmd_bench, concurrency="1,8,32,64")
            stage("system2", cmd_system2, frac=0.85, workers=None, prior=None, seeds=6, days=None, max_days=60,
                  k_min=16, k_max=64)
            cmd_stop_serve(ns())
        # con la CPU rimasta: ablazioni piccole (4 vCPU) solo se c'è un priore da valutare
        if resolve_prior(None):
            stage("ablation", cmd_ablation, frac=0.9, workers=None, max_workers=None, prior=None, seeds=8, days=None, max_days=120)
    jdump("pipeline.json", results)
    cmd_collect(ns(keep_raw=False))
    return 0 if all(v == 0 for v in results.values()) else 1


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vel_kaggle", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("selfcheck")
    p.add_argument("--target", choices=["t4", "tpu"], required=True)
    p.add_argument("--budget-h", type=float, default=8.5)
    p.add_argument("--reset-clock", action="store_true")
    p.set_defaults(fn=cmd_selfcheck)

    p = sub.add_parser("serve")
    p.add_argument("--target", choices=["t4", "tpu"], default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--mode", choices=["auto", "dp", "tp"], default="auto")
    p.add_argument("--tp", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-util", type=float, default=0.88)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--ready-timeout", type=float, default=2400)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("stop-serve")
    p.set_defaults(fn=cmd_stop_serve)

    p = sub.add_parser("bench")
    p.add_argument("--concurrency", default="1,8,32,64")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("phylo")
    p.add_argument("--frac", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-workers", type=int, default=None)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_phylo)

    for name, fn in (("ablation", cmd_ablation), ("system2", cmd_system2)):
        p = sub.add_parser(name)
        p.add_argument("--frac", type=float, default=0.6)
        p.add_argument("--workers", type=int, default=None)
        p.add_argument("--prior", default=None)
        p.add_argument("--seeds", type=int, default=20 if name == "ablation" else 6)
        p.add_argument("--days", type=int, default=None)
        p.add_argument("--max-days", type=int, default=240 if name == "ablation" else 60)
        p.add_argument("--force", action="store_true")
        if name == "ablation":
            p.add_argument("--max-workers", type=int, default=None)
        else:
            p.add_argument("--k-min", type=int, default=16)
            p.add_argument("--k-max", type=int, default=64)
        p.set_defaults(fn=fn)

    p = sub.add_parser("collect")
    p.add_argument("--keep-raw", action="store_true")
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("pipeline")
    p.add_argument("--target", choices=["t4", "tpu"], required=True)
    p.add_argument("--budget-h", type=float, default=8.5)
    p.add_argument("--model", default=None)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--phylo-days", type=int, default=60)
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_pipeline)

    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
