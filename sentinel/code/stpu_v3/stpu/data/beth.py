"""BETH (Highnam et al., 2021) -> record canonico Sentinel v1.

Sorgente: Kaggle ``katehighnam/beth-dataset``, licenza CC0-1.0 (verificata via API Kaggle
il 2026-12-12). File usati: ``labelled_{training,validation,testing}_data.csv`` e i file per
host ``labelled_2021may-*.csv`` (esclusi i ``*-dns.csv``, che hanno un altro formato).

Split SOLO per host, mai per riga:
  * host con almeno un evento ``evil=1`` o più del 2% di eventi ``sus=1`` -> test
  * host del file di validazione ufficiale non presenti nel training -> val
  * tutti gli altri host benigni -> train
Il nome host ``ubuntu`` compare sia nel training sia nella validazione ufficiali: per non
rischiare lo stesso host in due split va tutto in train.

Anti-leakage: ``sus``/``evil`` diventano colonne label_*; ``hostName`` solo ``host``;
``stackAddresses`` (indirizzi ASLR) e ``threadId`` grezzo non vengono usati come input.
"""
from __future__ import annotations

import ast
import glob
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..schema import COLUMNS, validate_row

OFFICIAL = {
    "train": "labelled_training_data.csv",
    "val": "labelled_validation_data.csv",
    "test": "labelled_testing_data.csv",
}
PER_HOST_GLOB = "labelled_2021may-*.csv"
# Nota: i file per host NON hanno threadId né mountNamespace (restano NA -> token NONE nel campo ns).
USECOLS = ["timestamp", "processId", "threadId", "parentProcessId", "userId", "mountNamespace",
           "processName", "hostName", "eventId", "eventName", "argsNum", "returnValue", "args", "sus", "evil"]


def find_beth_dir(root: str | Path = "/kaggle/input") -> Path:
    hits = sorted(glob.glob(str(Path(root) / "**" / OFFICIAL["train"]), recursive=True))
    if not hits:
        raise FileNotFoundError(f"BETH non trovato sotto {root}: collega il dataset katehighnam/beth-dataset")
    return Path(hits[0]).parent


def _parse_sockaddr(v: Any) -> tuple[str | None, str | None, int | None]:
    if v is None:
        return None, None, None
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return None, None, None
    if not isinstance(v, dict):
        return None, None, None
    fam = v.get("sa_family")
    addr = v.get("sin_addr") or v.get("sin6_addr") or v.get("sun_path")
    port = v.get("sin_port") or v.get("sin6_port")
    try:
        port = int(port) if port is not None else None
        if port is not None and not 0 <= port <= 65535:
            port = None
    except (TypeError, ValueError):
        port = None
    return (str(fam) if fam else None), (str(addr) if addr else None), port


def parse_args(s: str) -> dict[str, Any]:
    """Converte la colonna ``args`` di BETH negli argomenti canonici."""
    out: dict[str, Any] = {}
    if not isinstance(s, str) or s in ("", "[]"):
        return out
    try:
        items = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return out
    flags: list[str] = []
    for it in items:
        name, val = it.get("name"), it.get("value")
        if name in ("pathname", "filename", "oldpath", "newpath") and isinstance(val, str) and "path" not in out:
            out["path"] = val
        elif name == "addr":
            fam, addr, port = _parse_sockaddr(val)
            out["addr_family"], out["addr"], out["port"] = fam, addr, port
        elif name in ("flags", "cap", "option", "domain", "type", "mode") and isinstance(val, str):
            flags.append(val)
        elif name == "pid" and isinstance(val, int):
            out["target_pid"] = val
        elif name == "sig" and isinstance(val, int):
            out["signal"] = val
        elif name == "argv" and isinstance(val, list) and val:
            out["argv0"] = str(val[0])
    if flags:
        out["flags"] = "|".join(flags)
    return out


def _convert_chunk(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    parsed = [parse_args(a) for a in df["args"].tolist()]
    out = pd.DataFrame({
        "source": ["beth"] * n,
        "host": df["hostName"].astype(str).values,
        "ts_ns": np.rint(df["timestamp"].astype(np.float64).values * 1e9).astype(np.int64),
        "seq_key": [None] * n,
        "cgroup": [None] * n,
        "pid": df["processId"].astype("Int64").values,
        "tid": df["threadId"].astype("Int64").values,
        "ppid": df["parentProcessId"].astype("Int64").values,
        "uid": df["userId"].astype("Int64").values,
        "mnt_ns": df["mountNamespace"].astype("Int64").values,
        "comm": df["processName"].astype(str).values,
        "exe_identity": [None] * n,
        "event_name": df["eventName"].astype(str).values,
        "return_value": df["returnValue"].astype("Int64").values,
        "arg_path": [p.get("path") for p in parsed],
        "arg_addr_family": [p.get("addr_family") for p in parsed],
        "arg_addr": [p.get("addr") for p in parsed],
        "arg_port": pd.array([p.get("port") for p in parsed], dtype="Int64"),
        "arg_flags": [p.get("flags") for p in parsed],
        "arg_target_pid": pd.array([p.get("target_pid") for p in parsed], dtype="Int64"),
        "arg_signal": pd.array([p.get("signal") for p in parsed], dtype="Int64"),
        "arg_argv0": [p.get("argv0") for p in parsed],
        "verdict": [None] * n,
        "taint": pd.array([None] * n, dtype="Int64"),
        "label_sus": df["sus"].astype("Int64").values,
        "label_evil": df["evil"].astype("Int64").values,
        "label_attack_family": [None] * n,
        "meta_json": [json.dumps({"eventId": int(e), "argsNum": int(a)}, sort_keys=True) for e, a in
                      zip(df["eventId"].tolist(), df["argsNum"].tolist())],
    })
    return out.astype(COLUMNS)


def load_raw(beth_dir: Path, include_per_host: bool = True) -> pd.DataFrame:
    files = [beth_dir / f for f in OFFICIAL.values()]
    if include_per_host:
        files += [Path(p) for p in sorted(glob.glob(str(beth_dir / PER_HOST_GLOB))) if not p.endswith("-dns.csv")]
    frames = []
    for f in files:
        header = pd.read_csv(f, nrows=0).columns
        missing_required = {"timestamp", "processId", "hostName", "eventName", "args", "sus", "evil"} - set(header)
        if missing_required:
            raise ValueError(f"{f.name}: colonne obbligatorie mancanti {sorted(missing_required)}")
        d = pd.read_csv(f, usecols=[c for c in USECOLS if c in header])
        for c in USECOLS:
            if c not in d.columns:  # i file per host non hanno threadId né mountNamespace
                d[c] = pd.NA
        d["_file"] = f.name
        frames.append(d)
    # i file ufficiali vengono per primi: nei duplicati si tiene la riga più completa (con threadId)
    raw = pd.concat(frames, ignore_index=True)
    before = len(raw)
    raw = raw.drop_duplicates(subset=["hostName", "timestamp", "processId", "eventId", "args"], keep="first")
    raw.attrs["dedup_removed"] = before - len(raw)
    return raw


SUS_HOST_RATE = 0.02  # oltre il 2% di eventi 'sus' l'host non è benigno abbastanza per il pretraining


def assign_splits(raw: pd.DataFrame, extra_val_hosts: tuple[str, ...] = ()) -> dict[str, str]:
    """host -> split. Vedi docstring del modulo.

    ``extra_val_hosts``: host benigni spostati dal train alla validazione, per avere un insieme di
    calibrazione (conformal) di host mai visti abbastanza grande.
    Un host va in test se ha anche un solo evento evil=1 oppure più del 2% di eventi sus=1.
    Il secondo caso esiste davvero: ip-10-100-1-95 ha ~25% di eventi 'sus' e nessun 'evil';
    metterlo in train inquinerebbe il pretraining con comportamento sospetto.
    """
    h = raw["hostName"].astype(str)
    stats = raw.assign(_h=h).groupby("_h").agg(evil=("evil", "max"), sus_rate=("sus", "mean"))
    evil_hosts = set(stats.index[(stats["evil"] == 1) | (stats["sus_rate"] > SUS_HOST_RATE)])
    official_train = set(raw.loc[raw["_file"] == OFFICIAL["train"], "hostName"].astype(str))
    official_val = set(raw.loc[raw["_file"] == OFFICIAL["val"], "hostName"].astype(str))
    split = {}
    for h in sorted(raw["hostName"].astype(str).unique()):
        if h in evil_hosts:
            split[h] = "test"
        elif (h in official_val and h not in official_train) or h in extra_val_hosts:
            split[h] = "val"
        else:
            split[h] = "train"
    if not any(v == "val" for v in split.values()):
        raise RuntimeError("nessun host di validazione disgiunto dal training")
    return split


def convert(beth_dir: str | Path, out_dir: str | Path, workers: int | None = None,
            include_per_host: bool = True, chunk: int = 50_000,
            extra_val_hosts: tuple[str, ...] = ()) -> dict[str, Any]:
    """Converte BETH in ``out_dir/{train,val,test}.parquet`` e scrive ``manifest.json``."""
    beth_dir, out_dir = Path(beth_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(beth_dir, include_per_host)
    split = assign_splits(raw, extra_val_hosts)
    raw["_split"] = raw["hostName"].astype(str).map(split)
    workers = workers or max(1, min(32, (os.cpu_count() or 2) - 1))
    chunks = [raw.iloc[i:i + chunk] for i in range(0, len(raw), chunk)]
    if workers == 1:
        conv = [_convert_chunk(c) for c in chunks]
    else:
        # spawn: il processo padre può avere thread (JAX, pyarrow) e fork() rischierebbe deadlock
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            conv = list(ex.map(_convert_chunk, chunks))
    ev = pd.concat(conv, ignore_index=True)
    ev["_split"] = raw["_split"].values
    # una riga di controllo per ogni split, validata contro lo schema
    manifest: dict[str, Any] = {"source": "beth", "license": "CC0-1.0",
                                "kaggle_ref": "katehighnam/beth-dataset",
                                "dedup_removed": int(raw.attrs.get("dedup_removed", 0)),
                                "host_split": split, "splits": {}}
    for s in ("train", "val", "test"):
        part = ev[ev["_split"] == s].drop(columns=["_split"]).sort_values(["host", "ts_ns"], kind="stable")
        if len(part):
            r = {k: (None if pd.isna(v) else (int(v) if isinstance(v, (np.integer,)) else v))
                 for k, v in part.iloc[0].to_dict().items()}
            validate_row(r)
        part.to_parquet(out_dir / f"{s}.parquet", index=False)
        manifest["splits"][s] = {
            "rows": int(len(part)),
            "hosts": sorted(part["host"].unique().tolist()),
            "evil": int(part["label_evil"].fillna(0).sum()),
            "sus": int(part["label_sus"].fillna(0).sum()),
        }
    hosts_by_split = {s: set(v["hosts"]) for s, v in manifest["splits"].items()}
    for a in hosts_by_split:
        for b in hosts_by_split:
            if a < b and hosts_by_split[a] & hosts_by_split[b]:
                raise RuntimeError(f"host condivisi tra {a} e {b}: {hosts_by_split[a] & hosts_by_split[b]}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
