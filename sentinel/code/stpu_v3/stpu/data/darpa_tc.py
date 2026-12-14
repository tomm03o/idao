"""DARPA Transparent Computing, Engagement 3 (THEIA) -> record canonico Sentinel v1.

Sorgente: copia su Hugging Face ``alafage/darpa_tc_e3_theia`` (licenza dichiarata cc0-1.0), derivata
dal rilascio DARPA TC E3, pubblicato "in the public domain" (README-E3 del repository
darpa-i2o/Transparent-Computing, "as-is, nessuna garanzia"). Le etichette di attacco sono quelle
REAPr (Liu et al., IEEE S&P 2025; ``reapr_edge_labels.parquet`` = per ogni catena d'attacco, gli
event_uuid degli archi etichettati ``attack``). Citare entrambi i lavori se si usano le etichette.

File usati (tutti nella stessa cartella):
  event_table.parquet           src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec
  process_node_table.parquet    node_uuid, hash_id, path, cmd, index_id
  file_node_table.parquet       (colonne verificate a runtime: serve ``index_id`` e ``path``)
  netflow_node_table.parquet    node_uuid, hash_id, src_addr, src_port, dst_addr, dst_port, index_id
  reapr_edge_labels.parquet     attack_chain, vertex_uuid, vertex_label, edge_uuid

Mappatura: event_name = operation senza prefisso EVENT_ in minuscolo; soggetto = il nodo che sta nella
tabella dei processi (negli eventi read/recv l'arco va dall'oggetto al processo: verificato su dati
reali, un primo tentativo che assumeva src=processo dava comm vuoto sulle read); pid = index_id del nodo
processo (proxy stabile del pid, il pid reale non è nel rilascio); comm = basename di path;
arg_path = path del file (o dell'eseguibile per EXECUTE/FORK/CLONE verso un processo);
arg_addr/arg_port/arg_addr_family dai nodi netflow (AF_INET se l'indirizzo è un IP, AF_UNIX
se è un path, altrimenti vuoto).

Limiti da dire chiaramente:
  * È UN SOLO host, quindi lo split per host è impossibile. Regola usata: i processi etichettati
    ``attack`` (da archi REAPr) e tutto l'ultimo 25% della timeline vanno in test; il primo 60% va
    in train e il successivo 15% in val, ESCLUDENDO i processi d'attacco. Lo split è temporale
    e per processo, non per host: i numeri vanno letti come più ottimistici di uno split per host.
  * Il vocabolario degli eventi (EVENT_*) non coincide con quello delle syscall BETH: un
    tokenizzatore addestrato solo su BETH mapperebbe tutto a UNK. Il tokenizzatore va costruito
    sull'unione dei train delle sorgenti che si vogliono mescolare.
  * ~46 milioni di eventi: la conversione scrive in streaming a pezzi da ``batch_rows`` righe e
    non tiene mai tutto in memoria, ma l'output è di diversi GB.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..schema import COLUMNS

LICENSE = "CC0-1.0 (mirror HF) / pubblico dominio (rilascio DARPA TC E3), dati as-is"
CITATION = ("DARPA Transparent Computing Engagement 3 (THEIA). Etichette REAPr: Liu J., Inam M.A., Goyal A., "
            "Riddle A., Westfall K., Bates A. 'What We Talk About When We Talk About Logs', IEEE S&P 2025.")
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _basename(p: Any) -> str | None:
    if not isinstance(p, str) or p in ("", "N/A", "NA"):
        return None
    return p.rstrip("/").rsplit("/", 1)[-1][:64] or None


def _load_nodes(d: Path) -> dict[str, pd.DataFrame]:
    nodes = {}
    for name, need in (("process_node_table", {"index_id", "path"}), ("file_node_table", {"index_id", "path"}),
                       ("netflow_node_table", {"index_id", "dst_addr", "dst_port"})):
        df = pd.read_parquet(d / f"{name}.parquet")
        if not need <= set(df.columns):
            raise ValueError(f"{name}: colonne {sorted(need - set(df.columns))} mancanti (trovate {list(df.columns)})")
        nodes[name] = df.set_index("index_id")
    return nodes


def attack_sets(d: Path) -> tuple[set[str], set[str]]:
    """(event_uuid degli archi etichettati attack, uuid dei processi attack da reapr_node_labels)."""
    e = pd.read_parquet(d / "reapr_edge_labels.parquet")
    n = pd.read_parquet(d / "reapr_node_labels.parquet")
    edges = set(e.loc[e["vertex_label"].astype(str).str.lower() == "attack", "edge_uuid"].astype(str).str.upper())
    procs = set(n.loc[n["label"].astype(str).str.lower() == "attack", "uuid"].astype(str).str.upper())
    return edges, procs


def subject_ids(ev: pd.DataFrame, proc_index) -> np.ndarray:
    """Indice del nodo processo soggetto di ogni evento (vedi convert_batch)."""
    a, b = ev["src_index_id"].values, ev["dst_index_id"].values
    return np.where(np.isin(a, proc_index.values), a, b)


def convert_batch(ev: pd.DataFrame, nodes: dict[str, pd.DataFrame], attack_edges: set[str]) -> pd.DataFrame:
    proc, file_, net = nodes["process_node_table"], nodes["file_node_table"], nodes["netflow_node_table"]
    a, b = ev["src_index_id"].values, ev["dst_index_id"].values
    # direzione dei dati: per read/recv l'arco va dall'oggetto (file/socket) al processo, per write/send dal
    # processo all'oggetto. Il soggetto è sempre il nodo che sta nella tabella dei processi
    # (se lo sono entrambi, clone/execute, il soggetto è l'origine dell'arco).
    a_is_proc = np.isin(a, proc.index.values)
    src = np.where(a_is_proc, a, b)   # soggetto (processo)
    dst = np.where(a_is_proc, b, a)   # oggetto
    ppath = proc["path"].reindex(src).values
    d_proc = proc["path"].reindex(dst).values
    d_file = file_["path"].reindex(dst).values
    d_addr = net["dst_addr"].reindex(dst).values
    d_port = net["dst_port"].reindex(dst).values
    arg_path = np.where(pd.notna(d_file), d_file, d_proc)
    is_ip = np.array([isinstance(a, str) and bool(_IP.match(a)) for a in d_addr])
    is_unix = np.array([isinstance(a, str) and a.startswith("/") for a in d_addr])
    fam = np.where(is_ip, "AF_INET", np.where(is_unix, "AF_UNIX", None))
    n = len(ev)
    out = pd.DataFrame({
        "source": ["darpa_tc_e3_theia"] * n, "host": ["theia"] * n,
        "ts_ns": ev["timestamp_rec"].astype("int64").values, "seq_key": [None] * n, "cgroup": [None] * n,
        "pid": src, "tid": src, "ppid": pd.array([None] * n, dtype="Int64"), "uid": pd.array([None] * n, dtype="Int64"),
        "mnt_ns": pd.array([None] * n, dtype="Int64"),
        "comm": [_basename(p) for p in ppath], "exe_identity": [None] * n,
        "event_name": ev["operation"].astype(str).str.replace("EVENT_", "", regex=False).str.lower().values,
        "return_value": pd.array([None] * n, dtype="Int64"),
        "arg_path": arg_path, "arg_addr_family": fam,
        "arg_addr": np.where(is_ip | is_unix, d_addr, None),
        "arg_port": pd.array(np.where(is_ip, d_port, np.nan), dtype="Float64").astype("Int64"),
        "arg_flags": [None] * n, "arg_target_pid": pd.array([None] * n, dtype="Int64"),
        "arg_signal": pd.array([None] * n, dtype="Int64"), "arg_argv0": [None] * n,
        "verdict": [None] * n, "taint": pd.array([None] * n, dtype="Int64"),
        "label_sus": pd.array([None] * n, dtype="Int64"),
        "label_evil": ev["event_uuid"].astype(str).str.upper().isin(attack_edges).astype("int64").values,
        "label_attack_family": [None] * n, "meta_json": [None] * n,
    })
    return out.astype(COLUMNS)


def convert(src_dir: str | Path, out_dir: str | Path, max_events: int | None = None,
            batch_rows: int = 2_000_000) -> dict[str, Any]:
    """Converte in streaming e scrive train/val/test.parquet (un writer per split)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = _load_nodes(src_dir)
    attack_edges, attack_proc_uuids = attack_sets(src_dir)
    proc = nodes["process_node_table"]
    attack_ids = set(proc.index[proc["node_uuid"].astype(str).str.upper().isin(attack_proc_uuids)])

    pf = pq.ParquetFile(src_dir / "event_table.parquet")
    total = pf.metadata.num_rows
    n_take = min(total, max_events) if max_events else total
    # estremi temporali per le soglie 60% / 75% della timeline, da una passata sulla sola colonna tempo
    ts_all = pf.read(columns=["timestamp_rec"]).column(0).to_numpy()[:n_take]
    t0, t1 = int(ts_all.min()), int(ts_all.max())
    cut_train, cut_test = t0 + 0.60 * (t1 - t0), t0 + 0.75 * (t1 - t0)
    del ts_all

    writers: dict[str, Any] = {}
    counts = {s: {"rows": 0, "evil": 0} for s in ("train", "val", "test")}
    seen = 0
    for batch in pf.iter_batches(batch_size=batch_rows):
        ev = batch.to_pandas()
        if seen + len(ev) > n_take:
            ev = ev.iloc[: n_take - seen]
        seen += len(ev)
        df = convert_batch(ev, nodes, attack_edges)
        is_att_proc = np.isin(subject_ids(ev, proc.index), list(attack_ids))
        t = df["ts_ns"].values
        split = np.where(is_att_proc | (t >= cut_test), "test", np.where(t < cut_train, "train", "val"))
        for s in ("train", "val", "test"):
            part = df[split == s]
            if not len(part):
                continue
            tbl = pa.Table.from_pandas(part, preserve_index=False)
            if s not in writers:
                writers[s] = pq.ParquetWriter(out_dir / f"{s}.parquet", tbl.schema)
            writers[s].write_table(tbl)
            counts[s]["rows"] += len(part)
            counts[s]["evil"] += int(part["label_evil"].sum())
        if seen >= n_take:
            break
    for w in writers.values():
        w.close()
    man = {"source": "darpa_tc_e3_theia", "license": LICENSE, "citation": CITATION, "events_total": total,
           "events_converted": seen, "attack_edges": len(attack_edges), "attack_processes": len(attack_ids),
           "split_rule": "temporale+per processo: attacco e ultimo 25% -> test; primo 60% -> train; 60-75% -> val",
           "splits": counts}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man
