"""Tokenizzazione per campo degli eventi canonici Sentinel v1.

Ogni evento diventa un vettore di NF id interi, uno per campo (FIELDS). Il modello somma gli
embedding dei campi. Id riservati in ogni campo: 0 PAD, 1 MASK, 2 NONE (campo assente o primo
evento della sequenza per dt), 3 UNK (valore fuori vocabolario). I valori partono da 4.

Campi:
  event  vocabolario di event_name costruito SOLO sul train
  dt     bucket log2 del delta temporale in ns dall'evento precedente della stessa sequenza
  ret    0 | -errno esatto (1..150) | negativo altro | positivo in bucket log2
  pdir   hash dei primi due componenti del path, cifre normalizzate (/proc/378 -> /proc/#)
  pleaf  hash del basename normalizzato (cifre -> #, esadecimali lunghi -> @)
  net    famiglia indirizzo x classe porta (porta <1024 esatta, registrate in bucket log2, effimere)
  flags  hash dell'insieme dei flag simbolici (+ SIG=n per kill)
  comm   vocabolario di comm costruito SOLO sul train (min_count), il resto UNK
  uid    root | system (1-999) | user (1000-59999) | other
  ns     init_mnt_ns | altro namespace (container)
  tgt    relazione del pid bersaglio (kill/ptrace/peer): self | parent | init | gruppo | altro

Anti-leakage: host, label_*, verdict, meta_json non sono mai letti qui. Il vocabolario di comm
è costruito solo sugli host di train, quindi il nome di uno strumento d'attacco che compare
solo nel test diventa UNK. ``use_comm=False`` toglie del tutto il campo (ablazione).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import INIT_MNT_NS

PAD, MASK, NONE, UNK, BASE = 0, 1, 2, 3, 4
FIELDS = ("event", "dt", "ret", "pdir", "pleaf", "net", "flags", "comm", "uid", "ns", "tgt")
HASH_BUCKETS = {"pdir": 4096, "pleaf": 4096, "flags": 2048}
FAMILIES = {"AF_UNIX": 0, "AF_LOCAL": 0, "AF_INET": 1, "AF_INET6": 2, "AF_NETLINK": 3, "AF_UNSPEC": 4}
N_FAM = 6
PORT_CLASSES = 1024 + 1 + 17 + 1  # none, <1024 esatte, registrate (log2), effimere
DT_BUCKETS = 48
RET_SIZE = BASE + 1 + 150 + 1 + 33

_DIGITS = re.compile(r"\d+")
_HEXRUN = re.compile(r"[0-9a-fA-F]{8,}")


def stable_hash(s: str, buckets: int) -> int:
    h = hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest()
    return BASE + int.from_bytes(h, "little") % buckets


def norm_component(c: str) -> str:
    return _DIGITS.sub("#", _HEXRUN.sub("@", c))


def path_keys(p: str | None) -> tuple[str | None, str | None]:
    if not p:
        return None, None
    parts = [x for x in p.split("/") if x]
    if not parts:
        return "/", "/"
    head = "/" + "/".join(norm_component(x) for x in parts[:2]) if p.startswith("/") else "rel:" + norm_component(parts[0])
    return head, norm_component(parts[-1])


def ret_bucket(v: Any) -> int:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return NONE
    v = int(v)
    if v == 0:
        return BASE
    if v < 0:
        e = -v
        return BASE + e if e <= 150 else BASE + 151
    return BASE + 152 + min(32, v.bit_length())


def dt_bucket(delta_ns: int | None) -> int:
    if delta_ns is None:
        return NONE
    d = max(0, int(delta_ns))
    return BASE + min(DT_BUCKETS - 1, d.bit_length())


def port_class(port: Any) -> int:
    if port is None or port is pd.NA:
        return 0
    p = int(port)
    if p < 1024:
        return 1 + p
    if p < 49152:
        return 1 + 1024 + min(16, p.bit_length())
    return 1 + 1024 + 17


def net_id(fam: Any, port: Any) -> int:
    if (fam is None or fam is pd.NA) and (port is None or port is pd.NA):
        return NONE
    f = FAMILIES.get(str(fam), N_FAM - 1) if fam is not None and fam is not pd.NA else N_FAM - 1
    return BASE + f * PORT_CLASSES + port_class(port)


def uid_class(u: Any) -> int:
    if u is None or u is pd.NA:
        return NONE
    u = int(u)
    if u == 0:
        return BASE
    if 1 <= u <= 999:
        return BASE + 1
    if 1000 <= u <= 59999:
        return BASE + 2
    return BASE + 3


def ns_class(n: Any) -> int:
    if n is None or n is pd.NA:
        return NONE
    return BASE if int(n) == INIT_MNT_NS else BASE + 1


def tgt_class(t: Any, pid: Any, ppid: Any) -> int:
    if t is None or t is pd.NA:
        return NONE
    t = int(t)
    if pid is not None and pid is not pd.NA and t == int(pid):
        return BASE
    if ppid is not None and ppid is not pd.NA and t == int(ppid):
        return BASE + 1
    if t == 1:
        return BASE + 2
    if t <= 0:
        return BASE + 3
    return BASE + 4


def flags_key(flags: Any, signal: Any) -> str | None:
    toks: list[str] = []
    if isinstance(flags, str) and flags:
        toks += sorted(set(x.strip() for x in flags.split("|") if x.strip()))
    if signal is not None and signal is not pd.NA:
        toks.append(f"SIG={int(signal)}")
    return "|".join(toks) if toks else None


@dataclass
class Tokenizer:
    event_vocab: dict[str, int] = field(default_factory=dict)
    comm_vocab: dict[str, int] = field(default_factory=dict)
    use_comm: bool = True
    comm_min_count: int = 5
    version: str = "stpu.tok.v1"

    # ------------------------------------------------------------------ vocab
    def fit(self, train: pd.DataFrame) -> "Tokenizer":
        ev = Counter(train["event_name"].astype(str))
        self.event_vocab = {k: BASE + i for i, (k, _) in enumerate(sorted(ev.items(), key=lambda kv: (-kv[1], kv[0])))}
        cm = Counter(train["comm"].dropna().astype(str))
        keep = sorted([k for k, c in cm.items() if c >= self.comm_min_count], key=lambda k: (-cm[k], k))
        self.comm_vocab = {k: BASE + i for i, k in enumerate(keep)}
        return self

    @property
    def vocab_sizes(self) -> dict[str, int]:
        return {
            "event": BASE + max(len(self.event_vocab), 1),
            "dt": BASE + DT_BUCKETS,
            "ret": RET_SIZE,
            "pdir": BASE + HASH_BUCKETS["pdir"],
            "pleaf": BASE + HASH_BUCKETS["pleaf"],
            "net": BASE + N_FAM * PORT_CLASSES,
            "flags": BASE + HASH_BUCKETS["flags"],
            "comm": BASE + max(len(self.comm_vocab), 1),
            "uid": BASE + 4,
            "ns": BASE + 2,
            "tgt": BASE + 5,
        }

    # ------------------------------------------------------------------ encode
    def encode_frame(self, df: pd.DataFrame) -> np.ndarray:
        """DataFrame canonico già ordinato per sequenza e tempo -> [N, NF] int32 (dt escluso: 0)."""
        n = len(df)
        out = np.zeros((n, len(FIELDS)), dtype=np.int32)
        F = {f: i for i, f in enumerate(FIELDS)}
        out[:, F["event"]] = df["event_name"].astype(str).map(self.event_vocab).fillna(UNK).astype(np.int32).values
        out[:, F["ret"]] = np.fromiter((ret_bucket(v) for v in df["return_value"].tolist()), np.int32, n)

        paths = df["arg_path"].tolist()
        uniq = {p for p in paths if isinstance(p, str)}
        cache = {p: path_keys(p) for p in uniq}
        hd = {k: stable_hash(k, HASH_BUCKETS["pdir"]) for k in {v[0] for v in cache.values() if v[0]}}
        hl = {k: stable_hash(k, HASH_BUCKETS["pleaf"]) for k in {v[1] for v in cache.values() if v[1]}}
        out[:, F["pdir"]] = [hd[cache[p][0]] if isinstance(p, str) and cache[p][0] else NONE for p in paths]
        out[:, F["pleaf"]] = [hl[cache[p][1]] if isinstance(p, str) and cache[p][1] else NONE for p in paths]

        out[:, F["net"]] = [net_id(f, p) for f, p in zip(df["arg_addr_family"].tolist(), df["arg_port"].tolist())]
        fk = [flags_key(f, s) for f, s in zip(df["arg_flags"].tolist(), df["arg_signal"].tolist())]
        fh = {k: stable_hash(k, HASH_BUCKETS["flags"]) for k in set(fk) if k}
        out[:, F["flags"]] = [fh[k] if k else NONE for k in fk]
        if self.use_comm:
            out[:, F["comm"]] = df["comm"].map(self.comm_vocab).fillna(UNK).astype(np.int32).values
            out[df["comm"].isna().values, F["comm"]] = NONE
        else:
            out[:, F["comm"]] = NONE
        out[:, F["uid"]] = [uid_class(u) for u in df["uid"].tolist()]
        out[:, F["ns"]] = [ns_class(x) for x in df["mnt_ns"].tolist()]
        out[:, F["tgt"]] = [tgt_class(t, p, pp) for t, p, pp in
                            zip(df["arg_target_pid"].tolist(), df["pid"].tolist(), df["ppid"].tolist())]
        return out

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "version": self.version, "use_comm": self.use_comm, "comm_min_count": self.comm_min_count,
            "fields": FIELDS, "hash_buckets": HASH_BUCKETS, "vocab_sizes": self.vocab_sizes,
            "event_vocab": self.event_vocab, "comm_vocab": self.comm_vocab,
        }, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["version"] != cls.version:
            raise ValueError(f"versione tokenizzatore {d['version']} != {cls.version}")
        return cls(event_vocab=d["event_vocab"], comm_vocab=d["comm_vocab"],
                   use_comm=d["use_comm"], comm_min_count=d["comm_min_count"])


def sequence_keys(df: pd.DataFrame) -> pd.Series:
    """Chiave di sequenza: seq_key se presente, altrimenti host|pid."""
    pid = df["pid"].astype("string").fillna("?")
    base = df["host"].astype(str) + "|" + pid
    if "seq_key" in df and df["seq_key"].notna().any():
        return df["seq_key"].astype("string").fillna(base).astype(str)
    return base


@dataclass
class Windows:
    tokens: np.ndarray      # [W, L, NF] int32
    valid: np.ndarray       # [W, L] bool
    evil: np.ndarray        # [W, L] int8  (-1 = etichetta assente)
    sus: np.ndarray         # [W, L] int8
    seq_index: np.ndarray   # [W] int32 -> indice in seq_names
    seq_names: list[str]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, tokens=self.tokens, valid=self.valid, evil=self.evil, sus=self.sus,
                            seq_index=self.seq_index, seq_names=np.array(self.seq_names, dtype=object))

    @classmethod
    def load(cls, path: str | Path) -> "Windows":
        z = np.load(path, allow_pickle=True)
        return cls(z["tokens"], z["valid"], z["evil"], z["sus"], z["seq_index"], list(z["seq_names"]))

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


def build_windows(df: pd.DataFrame, tok: Tokenizer, seq_len: int, min_len: int = 2) -> Windows:
    """Ordina per (sequenza, tempo, tid), tokenizza, calcola dt e taglia finestre senza sovrapposizione."""
    df = df.copy()
    df["_seq"] = sequence_keys(df)
    df = df.sort_values(["_seq", "ts_ns", "tid"], kind="stable", na_position="first").reset_index(drop=True)
    ids = tok.encode_frame(df)
    seq = df["_seq"].values
    ts = df["ts_ns"].astype(np.int64).values
    new_seq = np.ones(len(df), dtype=bool)
    new_seq[1:] = seq[1:] != seq[:-1]
    delta = np.empty(len(df), dtype=np.int64)
    delta[0] = 0
    delta[1:] = ts[1:] - ts[:-1]
    dti = FIELDS.index("dt")
    ids[:, dti] = [NONE if s else dt_bucket(d) for s, d in zip(new_seq, delta)]
    evil = df["label_evil"].fillna(-1).astype(np.int8).values
    sus = df["label_sus"].fillna(-1).astype(np.int8).values

    starts = np.flatnonzero(new_seq).tolist() + [len(df)]
    names: list[str] = []
    w_tok, w_val, w_evil, w_sus, w_idx = [], [], [], [], []
    nf = len(FIELDS)
    for k in range(len(starts) - 1):
        a, b = starts[k], starts[k + 1]
        if b - a < min_len:
            continue
        names.append(seq[a])
        si = len(names) - 1
        for s in range(a, b, seq_len):
            e = min(b, s + seq_len)
            if e - s < min_len:
                continue
            t = np.zeros((seq_len, nf), np.int32)
            t[: e - s] = ids[s:e]  # una finestra che continua la sequenza conserva il dt vero
            v = np.zeros(seq_len, bool)
            v[: e - s] = True
            ev = np.full(seq_len, -1, np.int8)
            ev[: e - s] = evil[s:e]
            su = np.full(seq_len, -1, np.int8)
            su[: e - s] = sus[s:e]
            w_tok.append(t); w_val.append(v); w_evil.append(ev); w_sus.append(su); w_idx.append(si)
    if not w_tok:
        raise ValueError("nessuna finestra prodotta: dati vuoti o sequenze troppo corte")
    return Windows(np.stack(w_tok), np.stack(w_val), np.stack(w_evil), np.stack(w_sus),
                   np.array(w_idx, np.int32), names)
