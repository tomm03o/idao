"""Record evento canonico Sentinel v1 (vedi schema/sentinel_event_v1.schema.json).

Formato su disco: Parquet con colonne piatte (COLUMNS). Lo stesso record in JSON Lines usa
l'oggetto annidato descritto dallo schema JSON; ``row_to_json`` / ``json_to_row`` convertono.

Regola anti-leakage: le colonne in LABEL_COLUMNS e META_COLUMNS non entrano mai nel
tokenizzatore. ``host`` serve solo per lo split.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

SCHEMA_ID = "sentinel.event.v1"
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schema" / "sentinel_event_v1.schema.json"
INIT_MNT_NS = 4026531840  # inode di init_mnt_ns, costante nel kernel Linux (PROC_MNT_INIT_INO)

# colonna -> tipo (per Parquet/pandas). Le stringhe possono essere None.
COLUMNS: dict[str, str] = {
    "source": "string",
    "host": "string",
    "ts_ns": "int64",
    "seq_key": "string",
    "cgroup": "string",
    "pid": "Int64",
    "tid": "Int64",
    "ppid": "Int64",
    "uid": "Int64",
    "mnt_ns": "Int64",
    "comm": "string",
    "exe_identity": "string",
    "event_name": "string",
    "return_value": "Int64",
    "arg_path": "string",
    "arg_addr_family": "string",
    "arg_addr": "string",
    "arg_port": "Int64",
    "arg_flags": "string",
    "arg_target_pid": "Int64",
    "arg_signal": "Int64",
    "arg_argv0": "string",
    "verdict": "string",
    "taint": "Int64",
    "label_sus": "Int64",
    "label_evil": "Int64",
    "label_attack_family": "string",
    "meta_json": "string",
}
REQUIRED = ("source", "host", "ts_ns", "event_name")
LABEL_COLUMNS = ("label_sus", "label_evil", "label_attack_family", "verdict")
META_COLUMNS = ("meta_json", "host", "source")
ARG_FIELDS = ("path", "addr_family", "addr", "port", "flags", "target_pid", "signal", "argv0")


class SchemaError(ValueError):
    pass


def empty_row() -> dict[str, Any]:
    return {c: None for c in COLUMNS}


def validate_row(row: dict[str, Any]) -> None:
    """Validazione stretta di una riga piatta. Solleva SchemaError."""
    extra = set(row) - set(COLUMNS)
    if extra:
        raise SchemaError(f"colonne sconosciute: {sorted(extra)}")
    for c in REQUIRED:
        if row.get(c) is None or row.get(c) == "":
            raise SchemaError(f"campo obbligatorio mancante: {c}")
    if not isinstance(row["ts_ns"], int) or row["ts_ns"] < 0:
        raise SchemaError(f"ts_ns deve essere intero >= 0, trovato {row['ts_ns']!r}")
    for c, t in COLUMNS.items():
        v = row.get(c)
        if v is None:
            continue
        if t in ("int64", "Int64") and not isinstance(v, int):
            raise SchemaError(f"{c} deve essere intero, trovato {type(v).__name__}")
        if t == "string" and not isinstance(v, str):
            raise SchemaError(f"{c} deve essere stringa, trovato {type(v).__name__}")
    p = row.get("arg_port")
    if p is not None and not 0 <= p <= 65535:
        raise SchemaError(f"arg_port fuori range: {p}")
    if row.get("verdict") not in (None, "allow", "hold", "cut"):
        raise SchemaError(f"verdict non valido: {row['verdict']!r}")
    for c in ("label_sus", "label_evil"):
        if row.get(c) not in (None, 0, 1):
            raise SchemaError(f"{c} deve essere 0/1/None")
    ex = row.get("exe_identity")
    if ex is not None:
        parts = ex.rsplit(":", 2)
        if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
            raise SchemaError(f"exe_identity non nel formato exe:dev:ino: {ex!r}")


def row_to_json(row: dict[str, Any]) -> dict[str, Any]:
    """Riga piatta -> oggetto JSON conforme allo schema v1."""
    out: dict[str, Any] = {"schema": SCHEMA_ID}
    for c in ("source", "host", "ts_ns", "seq_key", "cgroup", "pid", "tid", "ppid", "uid", "mnt_ns",
              "comm", "exe_identity", "event_name", "return_value", "verdict", "taint"):
        if row.get(c) is not None:
            out[c] = row[c]
    args = {k: row.get(f"arg_{k}") for k in ARG_FIELDS if row.get(f"arg_{k}") is not None}
    if args:
        out["args"] = args
    labels = {k: row.get(f"label_{k}") for k in ("sus", "evil", "attack_family") if row.get(f"label_{k}") is not None}
    if labels:
        out["labels"] = labels
    if row.get("meta_json"):
        out["source_meta"] = json.loads(row["meta_json"])
    return out


def json_to_row(obj: dict[str, Any]) -> dict[str, Any]:
    """Oggetto JSON v1 (es. una riga JSONL scritta dall'agente Sentinel) -> riga piatta validata."""
    if obj.get("schema") != SCHEMA_ID:
        raise SchemaError(f"schema atteso {SCHEMA_ID}, trovato {obj.get('schema')!r}")
    row = empty_row()
    for c in ("source", "host", "ts_ns", "seq_key", "cgroup", "pid", "tid", "ppid", "uid", "mnt_ns",
              "comm", "exe_identity", "event_name", "return_value", "verdict", "taint"):
        row[c] = obj.get(c)
    for k, v in (obj.get("args") or {}).items():
        if k not in ARG_FIELDS:
            raise SchemaError(f"argomento sconosciuto: {k}")
        row[f"arg_{k}"] = v
    for k, v in (obj.get("labels") or {}).items():
        row[f"label_{k}"] = v
    if "source_meta" in obj:
        row["meta_json"] = json.dumps(obj["source_meta"], sort_keys=True)
    validate_row(row)
    return row


def read_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json_to_row(json.loads(line))
            except (SchemaError, json.JSONDecodeError) as e:
                raise SchemaError(f"{path}:{n}: {e}") from e


def to_frame(rows: list[dict[str, Any]]):
    import pandas as pd
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    return df.astype(COLUMNS)
