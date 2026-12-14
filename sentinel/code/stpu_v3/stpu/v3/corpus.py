"""Corpus v3: tokenizzazione veloce, finestre con contesto, contesto padre, mix di campagne.

Tre idee, ciascuna legata a un difetto misurato:

* **Finestre con sovrapposizione e maschera di scoring.** Con finestre disgiunte ogni evento a inizio
  finestra è predetto senza contesto, e un attaccante che gonfia un processo oltre L eventi sposta
  l'attacco dove il modello è cieco (AUROC 0,500 nel test di Gemini). Con stride < L ogni evento è
  *scorato* una sola volta (`score` marca le posizioni nuove) ma ha almeno L - stride eventi di contesto.
* **Contesto padre** (`ctx`): comm del processo padre, ricavato da (host, ppid). NONE dove il dato manca
  (THEIA non ha ppid).
* **Mix a due livelli**: peso esplicito per sorgente e temperatura alpha per host dentro la sorgente
  (P5: alpha = 0,5). Impedisce che 19 M di eventi THEIA o un solo host BETH dominino il training.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..schema import INIT_MNT_NS
from ..tokenizer import (
    BASE, DT_BUCKETS, FAMILIES, FIELDS, HASH_BUCKETS, N_FAM, NONE, PORT_CLASSES, UNK, Tokenizer, dt_bucket,
    flags_key, norm_component, path_keys, sequence_keys, stable_hash,
)
from .model import DOMAIN_IDS, V3_FIELDS, build_net_luts, convert_tokens_v1_to_v3

SOURCE_IDS = {"beth": 0, "sgym": 1, "theia": 2, "dongting": 3, "other": 4}
SOURCE_DOMAIN = {"beth": "beth", "sgym": "sgym", "theia": "darpa_tc_e3_theia", "dongting": "dongting", "other": "unknown"}


# ------------------------------------------------------------------------------------------- encode
def _bitlen(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0, np.frexp(v.astype(np.float64))[1], 0).astype(np.int64)


def fast_encode_frame(tok: Tokenizer, df: pd.DataFrame) -> np.ndarray:
    """Equivalente vettoriale di ``Tokenizer.encode_frame`` ([N, 11] v1, dt = 0). Vedi test di equivalenza."""
    n = len(df)
    out = np.zeros((n, len(FIELDS)), dtype=np.int32)
    F = {f: i for i, f in enumerate(FIELDS)}

    out[:, F["event"]] = df["event_name"].astype(str).map(tok.event_vocab).fillna(UNK).astype(np.int32).values

    rv = pd.to_numeric(df["return_value"], errors="coerce")
    na = rv.isna().values
    v = rv.fillna(0).astype(np.int64).values
    ret = np.where(v == 0, BASE,
                   np.where(v < 0, np.where(-v <= 150, BASE - v, BASE + 151),
                            BASE + 152 + np.minimum(32, _bitlen(np.abs(v)))))
    out[:, F["ret"]] = np.where(na, NONE, ret)

    paths = df["arg_path"]
    codes, uniq = pd.factorize(paths, use_na_sentinel=True)
    keys = [path_keys(p) if isinstance(p, str) else (None, None) for p in uniq]
    hd = np.array([stable_hash(k[0], HASH_BUCKETS["pdir"]) if k[0] else NONE for k in keys] + [NONE], dtype=np.int32)
    hl = np.array([stable_hash(k[1], HASH_BUCKETS["pleaf"]) if k[1] else NONE for k in keys] + [NONE], dtype=np.int32)
    out[:, F["pdir"]] = hd[codes]            # codice -1 (NA) -> ultimo elemento (NONE)
    out[:, F["pleaf"]] = hl[codes]

    fam = df["arg_addr_family"].astype("string")
    port = pd.to_numeric(df["arg_port"], errors="coerce")
    fam_na, port_na = fam.isna().values, port.isna().values
    fam_id = fam.map(lambda s: FAMILIES.get(str(s), N_FAM - 1)).fillna(N_FAM - 1).astype(np.int64).values
    fam_id = np.where(fam_na, N_FAM - 1, fam_id)
    p = port.fillna(0).astype(np.int64).values
    pc = np.where(port_na, 0, np.where(p < 1024, 1 + p,
                  np.where(p < 49152, 1 + 1024 + np.minimum(16, _bitlen(p)), 1 + 1024 + 17)))
    net = BASE + fam_id * PORT_CLASSES + pc
    out[:, F["net"]] = np.where(fam_na & port_na, NONE, net)

    fl = pd.DataFrame({"f": df["arg_flags"].astype("string"), "s": pd.to_numeric(df["arg_signal"], errors="coerce")})
    pair = pd.MultiIndex.from_frame(fl.assign(s=fl.s.astype("Float64")))
    c2, u2 = pd.factorize(pair)
    fk = [flags_key(a, None if pd.isna(b) else b) for a, b in u2]
    fh = np.array([stable_hash(k, HASH_BUCKETS["flags"]) if k else NONE for k in fk] + [NONE], dtype=np.int32)
    out[:, F["flags"]] = fh[c2]

    if tok.use_comm:
        cm = df["comm"].map(tok.comm_vocab).fillna(UNK).astype(np.int32).values
        out[:, F["comm"]] = np.where(df["comm"].isna().values, NONE, cm)
    else:
        out[:, F["comm"]] = NONE

    u = pd.to_numeric(df["uid"], errors="coerce")
    uv = u.fillna(-1).astype(np.int64).values
    uid = np.where(uv == 0, BASE, np.where((uv >= 1) & (uv <= 999), BASE + 1,
                   np.where((uv >= 1000) & (uv <= 59999), BASE + 2, BASE + 3)))
    out[:, F["uid"]] = np.where(u.isna().values, NONE, uid)

    ns = pd.to_numeric(df["mnt_ns"], errors="coerce")
    out[:, F["ns"]] = np.where(ns.isna().values, NONE, np.where(ns.fillna(0).astype(np.int64).values == INIT_MNT_NS, BASE, BASE + 1))

    t = pd.to_numeric(df["arg_target_pid"], errors="coerce")
    tv = t.fillna(0).astype(np.int64).values
    pid = pd.to_numeric(df["pid"], errors="coerce").fillna(-10**12).astype(np.int64).values
    ppid = pd.to_numeric(df["ppid"], errors="coerce").fillna(-10**12).astype(np.int64).values
    tgt = np.where(tv == pid, BASE, np.where(tv == ppid, BASE + 1,
                   np.where(tv == 1, BASE + 2, np.where(tv <= 0, BASE + 3, BASE + 4))))
    out[:, F["tgt"]] = np.where(t.isna().values, NONE, tgt)
    return out


# ------------------------------------------------------------------------------------------- windows
@dataclass
class Corpus:
    """Finestre v3 di una o più sorgenti, con i metadati che servono a split, mix e valutazione per host."""
    tokens: np.ndarray            # [W, L, 12] int16
    valid: np.ndarray             # [W, L] bool: evento presente
    score: np.ndarray             # [W, L] bool: evento da scorare qui (False = solo contesto di una finestra precedente)
    evil: np.ndarray              # [W, L] int8 (-1 assente)
    sus: np.ndarray               # [W, L] int8
    seq_index: np.ndarray         # [W] int32 -> seq_names
    seq_names: list[str]
    seq_host: np.ndarray          # [S] int32 -> hosts
    hosts: list[str]
    host_source: np.ndarray       # [H] int8 (SOURCE_IDS)
    ctx: np.ndarray               # [W] int32 comm del padre
    domain: np.ndarray            # [W] int32
    seq_parent: np.ndarray = None  # [S] int32 indice della sequenza padre (stesso host) o -1
    seq_t0: np.ndarray = None      # [S] int64 ns primo evento
    seq_t1: np.ndarray = None      # [S] int64 ns ultimo evento

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def win_host(self) -> np.ndarray:
        return self.seq_host[self.seq_index]

    @property
    def win_source(self) -> np.ndarray:
        return self.host_source[self.win_host]

    def take(self, idx: np.ndarray) -> "Corpus":
        return Corpus(self.tokens[idx], self.valid[idx], self.score[idx], self.evil[idx], self.sus[idx],
                      self.seq_index[idx], self.seq_names, self.seq_host, self.hosts, self.host_source,
                      self.ctx[idx], self.domain[idx], self.seq_parent, self.seq_t0, self.seq_t1)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, tokens=self.tokens, valid=self.valid, score=self.score, evil=self.evil,
                            sus=self.sus, seq_index=self.seq_index, seq_names=np.array(self.seq_names, dtype=object),
                            seq_host=self.seq_host, hosts=np.array(self.hosts, dtype=object),
                            host_source=self.host_source, ctx=self.ctx, domain=self.domain,
                            seq_parent=self.seq_parent, seq_t0=self.seq_t0, seq_t1=self.seq_t1)

    @classmethod
    def load(cls, path: str | Path) -> "Corpus":
        z = np.load(path, allow_pickle=True)
        return cls(z["tokens"], z["valid"], z["score"], z["evil"], z["sus"], z["seq_index"], list(z["seq_names"]),
                   z["seq_host"], list(z["hosts"]), z["host_source"], z["ctx"], z["domain"],
                   z["seq_parent"], z["seq_t0"], z["seq_t1"])

    @staticmethod
    def concat(parts: list["Corpus"]) -> "Corpus":
        """Unisce corpus; gli host con lo stesso nome (blocchi dello stesso host) restano UN host."""
        hosts, host_source, seq_names, seq_host = [], [], [], []
        host_ix: dict[str, int] = {}
        toks, vals, scs, evs, sus, sidx, ctx, dom = [], [], [], [], [], [], [], []
        par, t0s, t1s = [], [], []
        for c in parts:
            s0 = len(seq_names)
            remap = np.zeros(len(c.hosts), np.int32)
            for i, h in enumerate(c.hosts):
                if h not in host_ix:
                    host_ix[h] = len(hosts); hosts.append(h); host_source.append(int(c.host_source[i]))
                remap[i] = host_ix[h]
            seq_names += c.seq_names
            seq_host += list(remap[c.seq_host])
            par.append(np.where(c.seq_parent >= 0, c.seq_parent + s0, -1)); t0s.append(c.seq_t0); t1s.append(c.seq_t1)
            toks.append(c.tokens); vals.append(c.valid); scs.append(c.score); evs.append(c.evil); sus.append(c.sus)
            sidx.append(c.seq_index + s0); ctx.append(c.ctx); dom.append(c.domain)
        return Corpus(np.concatenate(toks), np.concatenate(vals), np.concatenate(scs), np.concatenate(evs),
                      np.concatenate(sus), np.concatenate(sidx).astype(np.int32), seq_names,
                      np.asarray(seq_host, np.int32), hosts, np.asarray(host_source, np.int8),
                      np.concatenate(ctx), np.concatenate(dom), np.concatenate(par).astype(np.int32),
                      np.concatenate(t0s), np.concatenate(t1s))


def build_corpus(df: pd.DataFrame, tok: Tokenizer, source: str, L: int = 256, stride: int | None = None,
                 min_len: int = 2, max_windows_per_seq: int | None = None) -> Corpus:
    """DataFrame canonico -> Corpus v3. ``stride`` < L produce finestre sovrapposte (contesto >= L - stride)."""
    stride = stride or L
    assert 0 < stride <= L
    df = df.copy()
    df["_seq"] = sequence_keys(df)
    df = df.sort_values(["_seq", "ts_ns", "tid"], kind="stable", na_position="first").reset_index(drop=True)
    ids = fast_encode_frame(tok, df)
    seq = df["_seq"].values
    ts = df["ts_ns"].astype(np.int64).values
    new_seq = np.ones(len(df), dtype=bool)
    new_seq[1:] = seq[1:] != seq[:-1]
    delta = np.zeros(len(df), dtype=np.int64)
    delta[1:] = ts[1:] - ts[:-1]
    ids[:, FIELDS.index("dt")] = np.where(new_seq, NONE, BASE + np.minimum(DT_BUCKETS - 1, _bitlen(np.maximum(delta, 0))))
    fam_lut, port_lut = build_net_luts()
    t12 = convert_tokens_v1_to_v3(ids[:, None, :], fam_lut, port_lut)[:, 0, :]
    evil = df["label_evil"].fillna(-1).astype(np.int8).values
    sus = df["label_sus"].fillna(-1).astype(np.int8).values

    # contesto padre: comm del ppid nello stesso host (prima occorrenza), id del tokenizer
    comm_id = ids[:, FIELDS.index("comm")]
    host_arr = df["host"].astype(str).values
    pid_arr = pd.to_numeric(df["pid"], errors="coerce")
    ppid_arr = pd.to_numeric(df["ppid"], errors="coerce")
    key_self = pd.Series(host_arr) + "|" + pid_arr.astype("string").fillna("?").values
    first = pd.DataFrame({"k": key_self.values, "c": comm_id}).drop_duplicates("k")
    comm_of = dict(zip(first.k, first.c))
    key_par = pd.Series(host_arr) + "|" + ppid_arr.astype("string").fillna("?").values

    starts = np.flatnonzero(new_seq).tolist() + [len(df)]
    hosts: list[str] = []
    host_ix: dict[str, int] = {}
    seq_names: list[str] = []
    seq_host: list[int] = []
    seq_pkey: list[str | None] = []
    seq_t0: list[int] = []
    seq_t1: list[int] = []
    W_tok, W_val, W_sc, W_ev, W_su, W_sx, W_ctx = [], [], [], [], [], [], []
    nf = t12.shape[1]
    for k in range(len(starts) - 1):
        a, b = starts[k], starts[k + 1]
        if b - a < min_len:
            continue
        h = host_arr[a]
        if h not in host_ix:
            host_ix[h] = len(hosts); hosts.append(h)
        seq_names.append(seq[a]); seq_host.append(host_ix[h])
        si = len(seq_names) - 1
        pk = key_par.iloc[a]
        seq_pkey.append(None if pd.isna(ppid_arr.iloc[a]) else pk)
        seq_t0.append(int(ts[a])); seq_t1.append(int(ts[b - 1]))
        pctx = comm_of.get(pk, NONE) if not pd.isna(ppid_arr.iloc[a]) else NONE
        wins = []
        s = a
        while True:
            e = min(b, s + L)
            wins.append((s, e))
            if e >= b:
                break
            s += stride
        if max_windows_per_seq and len(wins) > max_windows_per_seq:
            keep = np.unique(np.linspace(0, len(wins) - 1, max_windows_per_seq).round().astype(int))
            has_evil = [i for i, (x, y) in enumerate(wins) if (evil[x:y] == 1).any()]
            wins = [wins[i] for i in sorted(set(keep.tolist()) | set(has_evil))]
        prev_end = a
        for (s, e) in wins:
            if e - s < min_len and prev_end > a:
                continue
            t = np.zeros((L, nf), np.int16); t[: e - s] = t12[s:e]
            v = np.zeros(L, bool); v[: e - s] = True
            sc = np.zeros(L, bool); sc[: e - s] = (np.arange(s, e) >= prev_end)
            ev = np.full(L, -1, np.int8); ev[: e - s] = evil[s:e]
            su = np.full(L, -1, np.int8); su[: e - s] = sus[s:e]
            W_tok.append(t); W_val.append(v); W_sc.append(sc); W_ev.append(ev); W_su.append(su)
            W_sx.append(si); W_ctx.append(pctx)
            prev_end = max(prev_end, e)
    if not W_tok:
        raise ValueError("nessuna finestra prodotta")
    dom = DOMAIN_IDS[SOURCE_DOMAIN[source]]
    name_ix = {n: i for i, n in enumerate(seq_names)}
    # chiave sequenza = "host|pid" (sequence_keys) quando seq_key e' assente; con seq_key esplicito il nome e' lo stesso
    seq_parent = np.array([name_ix.get(k, -1) if k is not None else -1 for k in seq_pkey], dtype=np.int32)
    return Corpus(np.stack(W_tok), np.stack(W_val), np.stack(W_sc), np.stack(W_ev), np.stack(W_su),
                  np.asarray(W_sx, np.int32), seq_names, np.asarray(seq_host, np.int32), hosts,
                  np.full(len(hosts), SOURCE_IDS[source], np.int8), np.asarray(W_ctx, np.int32),
                  np.full(len(W_tok), dom, np.int32), seq_parent, np.asarray(seq_t0, np.int64),
                  np.asarray(seq_t1, np.int64))


def build_corpus_chunked(df: pd.DataFrame, tok: Tokenizer, source: str, L: int = 256, stride: int | None = None,
                         max_rows: int = 1_200_000, **kw) -> Corpus:
    """Come ``build_corpus`` ma a blocchi di host interi (o di processi interi se l'host è uno solo): il picco
    di RAM è ~ max_rows invece dell'intero DataFrame. I genitori fuori blocco perdono il collegamento."""
    if len(df) <= max_rows:
        return build_corpus(df, tok, source, L, stride, **kw)
    host = df["host"].astype(str).values
    codes, uniq = pd.factorize(host)
    if len(uniq) > 8:
        cnt = np.bincount(codes)
        group = np.zeros(len(uniq), dtype=np.int64)
        acc, g = 0, 0
        for i in np.argsort(uniq):
            if acc + cnt[i] > max_rows and acc > 0:
                g += 1; acc = 0
            group[i] = g; acc += cnt[i]
        gid = group[codes]
    else:
        key = sequence_keys(df).map(lambda x: zlib.crc32(str(x).encode())).values
        gid = (key % max(2, int(np.ceil(len(df) / max_rows)))).astype(np.int64)
    parts = []
    for g in np.unique(gid):
        parts.append(build_corpus(df[gid == g], tok, source, L, stride, **kw))
    return Corpus.concat(parts)


# ------------------------------------------------------------------------------------------- mix
class MixtureSampler:
    """Campionamento a due livelli: sorgente (pesi espliciti) -> host (prop. a n_eventi^alpha) -> finestra."""

    def __init__(self, corpus: Corpus, source_weights: dict[str, float], alpha: float = 0.5, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        wh = corpus.win_host
        wsrc = corpus.host_source[wh]
        n_ev = corpus.valid.sum(1)
        self.sources: list[int] = []
        self.src_p: list[float] = []
        self.by_host: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.src_hosts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        names = {v: k for k, v in SOURCE_IDS.items()}
        for sid in np.unique(wsrc):
            w = float(source_weights.get(names[int(sid)], 0.0))
            if w <= 0:
                continue
            hs = np.unique(wh[wsrc == sid])
            cnt = np.array([n_ev[wh == h].sum() for h in hs], dtype=np.float64)
            p = cnt ** alpha
            self.src_hosts[int(sid)] = (hs, p / p.sum())
            for h in hs:
                self.by_host[int(h)] = (np.flatnonzero(wh == h), None)
            self.sources.append(int(sid)); self.src_p.append(w)
        s = np.asarray(self.src_p); self.src_p = s / s.sum()

    def sample(self, bs: int) -> np.ndarray:
        srcs = self.rng.choice(len(self.sources), size=bs, p=self.src_p)
        out = np.empty(bs, dtype=np.int64)
        for j, si in enumerate(srcs):
            hs, p = self.src_hosts[self.sources[int(si)]]
            h = int(hs[self.rng.choice(len(hs), p=p)])
            idx = self.by_host[h][0]
            out[j] = idx[self.rng.integers(len(idx))]
        return out

    def expected_shares(self, corpus: Corpus) -> dict[str, float]:
        names = {v: k for k, v in SOURCE_IDS.items()}
        return {names[s]: float(p) for s, p in zip(self.sources, self.src_p)}


# ------------------------------------------------------------------------------------------- campagne
@dataclass
class CampaignRow:
    campaign: str
    source: str
    host: str
    family: str | None       # None = benigno
    split: str               # train | cal | test
    grammar: str             # gruppo di indipendenza: campagne dello stesso gruppo NON sono indipendenti
    meta: dict = field(default_factory=dict)


def split_benign_by_host(name: str, train: int = 60, cal: int = 20) -> str:
    u = zlib.crc32(name.encode()) % 100
    return "train" if u < train else ("cal" if u < train + cal else "test")


def registry_from_sgym(manifests: Iterable[dict]) -> list[CampaignRow]:
    """Righe per episodi sgym. Gli attacchi sono sempre `test`: Stage A impara solo il normale."""
    rows = []
    for m in manifests:
        for name, v in m.items():
            fam = v.get("family") if v.get("evil") else None
            split = "test" if fam else split_benign_by_host(name)
            rows.append(CampaignRow(name, "sgym", name, fam, split, grammar="sgym-46-primitive",
                                    meta={k: v[k] for k in ("channel", "run") if k in v}))
    return rows


def independence_report(rows: list[CampaignRow], beth_attack_hosts: tuple[str, ...] = ("ip-10-100-1-217", "ip-10-100-1-105", "ip-10-100-1-4"),
                        theia_campaigns: int = 1) -> dict:
    """Quante campagne INDIPENDENTI abbiamo davvero. Gli episodi sgym condividono una grammatica: contano per famiglia."""
    attacks = [r for r in rows if r.family]
    by_grammar: dict[str, set] = {}
    for r in attacks:
        by_grammar.setdefault(r.grammar, set()).add(r.family)
    sg = len([r for r in attacks if r.source == "sgym"])
    return {
        "sgym_attack_episodes": sg,
        "sgym_independent_units": sum(len(f) for g, f in by_grammar.items() if g.startswith("sgym")),
        "beth_independent_campaigns": len(beth_attack_hosts),
        "theia_independent_campaigns": theia_campaigns,
        "effective_independent_total": sum(len(f) for g, f in by_grammar.items() if g.startswith("sgym")) + len(beth_attack_hosts) + theia_campaigns,
        "note": "Gli episodi sgym sono estrazioni di UNA grammatica: l'unità indipendente è la famiglia (10), non l'episodio (577).",
    }
