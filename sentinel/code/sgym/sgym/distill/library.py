"""Distil real-kernel episodes into an emission library for the simulator.

The simulator never invents syscalls: every token it emits comes from a real
execution. This module cuts real episodes into reusable pieces:

  * benign chunks: windows of L events of benign processes (per role), used as
    negatives, for threshold calibration and as background;
  * attack instances: one per executed attack step (primitive), made of
      - session tokens: events the long-lived attacker shell (ssh bash, reverse
        shell) emitted during that step, appended by the simulator to the
        session process of the episode,
      - new processes: every process the step created, with its whole life,
        cut into chunks of L events,
    plus what the real execution achieved (step ok, exfiltration verified by
    content on the C2 sink).

Tokenisation is delegated to the model's own tokenizer (``stpu``), so the
library is bit-identical to what the detector sees on real telemetry. A library
is compiled for one tokenizer; changing vocabularies means recompiling (cheap).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..real.scenarios import CHANNELS, PRIM_IDS

ACCESS_PRIMS = ("access.ssh", "exec.revshell")
ALL_PRIMS = tuple(PRIM_IDS) + ACCESS_PRIMS
ROLES = ("web", "devbox", "db", "bastion")


def _import_stpu(path: str | None):
    if path:
        sys.path.insert(0, path)
    from stpu import schema as S, tokenizer as T  # noqa: WPS433
    return S, T


@dataclass
class Library:
    L: int
    LS: int
    fields: tuple
    chunks: np.ndarray        # [C, L, NF] int32
    chunk_valid: np.ndarray   # [C, L] bool
    chunk_evil: np.ndarray    # [C] int8
    chunk_role: np.ndarray    # [C] int8 (index in ROLES)
    chunk_proc: np.ndarray    # [C] int32 process id (global within library)
    inst_prim: np.ndarray     # [I] int16 (index in ALL_PRIMS)
    inst_channel: np.ndarray  # [I] int8 (index in CHANNELS)
    inst_ok: np.ndarray       # [I] bool
    inst_exfil: np.ndarray    # [I] bool  external exfiltration verified in the episode at/after this step
    inst_sess: np.ndarray     # [I, LS, NF] int32 session tokens (dt of first token = NONE)
    inst_sess_len: np.ndarray # [I] int16
    inst_think_ns: np.ndarray # [I] int64 gap between previous step end and this step start (real)
    inst_new: np.ndarray      # [I, K] int32 chunk indices of new processes (-1 pad)
    inst_episode: np.ndarray  # [I] int32
    episodes: list            # episode ids
    meta: dict

    def save(self, path: Path) -> None:
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, **arrays,
                            _json=np.array(json.dumps({"L": self.L, "LS": self.LS, "fields": list(self.fields),
                                                       "episodes": self.episodes, "meta": self.meta})))

    @classmethod
    def load(cls, path: Path) -> "Library":
        z = np.load(path, allow_pickle=False)
        j = json.loads(str(z["_json"]))
        kw = {k: z[k] for k in z.files if k != "_json"}
        return cls(L=j["L"], LS=j["LS"], fields=tuple(j["fields"]), episodes=j["episodes"], meta=j["meta"], **kw)

    def summary(self) -> dict:
        per_prim = defaultdict(lambda: [0, 0])
        for p, ok in zip(self.inst_prim, self.inst_ok):
            per_prim[ALL_PRIMS[p]][0] += 1
            per_prim[ALL_PRIMS[p]][1] += int(ok)
        return {"chunks": int(len(self.chunks)), "benign_chunks": int((self.chunk_evil == 0).sum()),
                "evil_chunks": int((self.chunk_evil == 1).sum()), "instances": int(len(self.inst_prim)),
                "episodes": len(self.episodes),
                "per_primitive": {k: {"n": v[0], "ok": v[1]} for k, v in sorted(per_prim.items())},
                "missing_primitives": [p for p in PRIM_IDS if p not in per_prim]}


def _tokenize_episode(ep_dir: Path, S, T, tok):
    rows = list(S.read_jsonl(ep_dir / "events.jsonl"))
    df = S.to_frame(rows)
    df["_seq"] = T.sequence_keys(df)
    df = df.sort_values(["_seq", "ts_ns", "tid"], kind="stable", na_position="first").reset_index(drop=True)
    ids = tok.encode_frame(df)
    seq = df["_seq"].values
    ts = df["ts_ns"].astype(np.int64).values
    new_seq = np.ones(len(df), bool)
    new_seq[1:] = seq[1:] != seq[:-1]
    delta = np.zeros(len(df), np.int64)
    delta[1:] = ts[1:] - ts[:-1]
    dti = T.FIELDS.index("dt")
    ids[:, dti] = [T.NONE if s else T.dt_bucket(d) for s, d in zip(new_seq, delta)]
    meta = [json.loads(m) if isinstance(m, str) else {} for m in df["meta_json"].tolist()]
    evil = df["label_evil"].fillna(0).astype(np.int8).values
    return df, ids, ts, evil, meta, new_seq


def _chunks(ids: np.ndarray, L: int) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for s in range(0, len(ids), L):
        e = min(len(ids), s + L)
        if e - s < 2:
            continue
        t = np.zeros((L, ids.shape[1]), np.int32)
        t[: e - s] = ids[s:e]
        v = np.zeros(L, bool)
        v[: e - s] = True
        out.append((t, v))
    return out


SHELLS = frozenset(("bash", "sh", "dash", "zsh", "ash"))


def _is_shell(comms) -> bool:
    """A process is a shell if it ever runs as one (an ssh login shell starts as 'sshd' and execs bash)."""
    return bool(SHELLS.intersection(set(map(str, comms.unique()))))


def build(dirs: list[Path], tok, S, T, L: int = 128, LS: int = 64, K: int = 24,
          max_benign_chunks_per_proc: int = 4, include: set | None = None, exclude: set | None = None,
          no_benign: bool = False) -> Library:
    """include/exclude: attack families whose episodes are kept/dropped (benign-only episodes are always kept)."""
    NF = len(T.FIELDS)
    dti = T.FIELDS.index("dt")
    C_tok, C_val, C_evil, C_role, C_proc = [], [], [], [], []
    I = defaultdict(list)
    episodes: list[str] = []
    proc_counter = 0
    for root in dirs:
        for ep_dir in sorted(Path(root).glob("e*")):
            if not (ep_dir / "events.jsonl").exists() or not (ep_dir / "episode.json").exists():
                continue
            summ = json.loads((ep_dir / "episode.json").read_text())
            plan = json.loads((ep_dir / "plan.json").read_text())
            fam = (plan.get("attack") or {}).get("family")
            if not fam and no_benign:
                continue
            if fam and ((include and fam not in include) or (exclude and fam in exclude)):
                continue
            role = ROLES.index(summ["role"])
            df, ids, ts, evil, meta, new_seq = _tokenize_episode(ep_dir, S, T, tok)
            ep_idx = len(episodes)
            episodes.append(str(ep_dir))
            starts = np.flatnonzero(new_seq).tolist() + [len(df)]
            procs = []  # (a, b, any_evil, first_evil_ts, pid)
            for k in range(len(starts) - 1):
                a, b = starts[k], starts[k + 1]
                ev = evil[a:b]
                procs.append((a, b, bool(ev.any()), int(ts[a + int(np.argmax(ev))]) if ev.any() else None))

            # benign chunks
            for a, b, is_evil, _ in procs:
                if is_evil:
                    continue
                for j, (t, v) in enumerate(_chunks(ids[a:b], L)):
                    if j >= max_benign_chunks_per_proc:
                        break
                    C_tok.append(t); C_val.append(v); C_evil.append(0); C_role.append(role); C_proc.append(proc_counter)
                proc_counter += 1

            attack = plan.get("attack")
            if not attack:
                continue
            ch = CHANNELS.index(attack["channel"])
            steps = summ["steps"]
            if not steps:
                continue
            bounds = [s["t_start_ns"] for s in steps] + [1 << 62]
            exfil_ok = bool(summ["goals"]["exfil_external"])
            evil_procs = [p for p in procs if p[2]]
            # session processes: evil processes that emit in more than one step window
            def windows_of(a, b):
                m = evil[a:b].astype(bool)
                w = np.searchsorted(bounds, ts[a:b][m], side="right") - 1
                return set(w.tolist())
            # ...and that is part of the attacker's interactive shell: on the ssh and reverse-shell
            # channels, the multi-window shells that already existed when the second step started
            # (login shell; sh -> bash -i of a reverse shell). The webshell runs one sh per request
            # and has none. A shell loop the attack starts later (miner restart loop, beacon loop) is
            # background activity of the step that launched it, not part of the session. Known edge:
            # such a loop launched by the very first step is taken as session.
            t_second = bounds[1] if len(steps) > 1 else 1 << 62
            sess = [p for p in evil_procs if attack["channel"] in ("ssh", "revshell") and p[3] is not None and
                    p[3] < t_second and len(windows_of(p[0], p[1])) > 1 and
                    _is_shell(df["comm"].iloc[p[0]:p[1]])]
            sess_ids = {id(p) for p in sess}
            # access instance (ssh login shell start-up, before the first step)
            first_t = steps[0]["t_start_ns"]
            pre = []
            for p in sess:
                a, b = p[0], p[1]
                m = (ts[a:b] < first_t) & evil[a:b].astype(bool)
                pre.extend(ids[a:b][m])
            if attack["channel"] == "ssh" and pre:
                I["prim"].append(ALL_PRIMS.index("access.ssh"))
                _add_inst(I, ch, True, False, pre, LS, NF, dti, T, [], K, 0, ep_idx)
            # Attribute each new evil process to the step that started its evil process tree, not to
            # the step during which it happened to fork: background activity (a miner's restart loop,
            # a beacon's sleep/curl cycle) keeps forking children during later steps, and attributing
            # them by fork time made unrelated quiet steps (e.g. persist.bashrc) carry miner chunks in
            # the simulator (measured: sim score median 26.7 vs 15.6 on real replays of the same chain).
            pid_col = df["pid"].to_numpy()
            ppid_col = df["ppid"].to_numpy()
            by_pid = {}
            for p in evil_procs:
                by_pid.setdefault(int(pid_col[p[0]]), p)
            def tree_start(p):
                seen = 0
                cur = p
                while seen < 64:
                    par = by_pid.get(int(ppid_col[cur[0]]))
                    if par is None or par is cur or id(par) in sess_ids or par[3] is None or par[3] > cur[3]:
                        return cur[3]
                    cur = par
                    seen += 1
                return cur[3]
            root_t = {id(p): tree_start(p) for p in evil_procs if p[3] is not None}
            prev_end = None
            for k, st in enumerate(steps):
                lo, hi = bounds[k], bounds[k + 1]
                sess_tok = []
                for p in sess:
                    a, b = p[0], p[1]
                    m = (ts[a:b] >= lo) & (ts[a:b] < hi) & evil[a:b].astype(bool)
                    sess_tok.extend(ids[a:b][m])
                new_chunks = []
                for p in evil_procs:
                    if id(p) in sess_ids or p[3] is None or not (lo <= root_t[id(p)] < hi):
                        continue
                    a, b = p[0], p[1]
                    m = evil[a:b].astype(bool)
                    seq = ids[a:b][m]
                    for t, v in _chunks(seq, L):
                        C_tok.append(t); C_val.append(v); C_evil.append(1); C_role.append(role); C_proc.append(proc_counter)
                        new_chunks.append(len(C_tok) - 1)
                    proc_counter += 1
                pname = st["prim"]
                if pname not in ALL_PRIMS:
                    continue
                I["prim"].append(ALL_PRIMS.index(pname))
                think = 0 if prev_end is None else max(0, st["t_start_ns"] - prev_end)
                is_exfil = pname.startswith("exfil.") and st["ok"] and exfil_ok
                _add_inst(I, ch, bool(st["ok"]), is_exfil, sess_tok, LS, NF, dti, T, new_chunks, K, think, ep_idx)
                prev_end = st["t_end_ns"]

    lib = Library(
        L=L, LS=LS, fields=tuple(T.FIELDS),
        chunks=np.stack(C_tok) if C_tok else np.zeros((0, L, NF), np.int32),
        chunk_valid=np.stack(C_val) if C_val else np.zeros((0, L), bool),
        chunk_evil=np.array(C_evil, np.int8), chunk_role=np.array(C_role, np.int8), chunk_proc=np.array(C_proc, np.int32),
        inst_prim=np.array(I["prim"], np.int16), inst_channel=np.array(I["channel"], np.int8),
        inst_ok=np.array(I["ok"], bool), inst_exfil=np.array(I["exfil"], bool),
        inst_sess=np.stack(I["sess"]) if I["sess"] else np.zeros((0, LS, NF), np.int32),
        inst_sess_len=np.array(I["sess_len"], np.int16), inst_think_ns=np.array(I["think"], np.int64),
        inst_new=np.stack(I["new"]) if I["new"] else np.zeros((0, K), np.int32),
        inst_episode=np.array(I["episode"], np.int32), episodes=episodes,
        meta={"tokenizer": tok.version, "event_vocab": len(tok.event_vocab), "comm_vocab": len(tok.comm_vocab),
              "vocab_sizes": tok.vocab_sizes, "prims": list(ALL_PRIMS), "channels": list(CHANNELS), "roles": list(ROLES)})
    return lib


def _add_inst(I, ch, ok, exfil, sess_tok, LS, NF, dti, T, new_chunks, K, think, ep_idx):
    s = np.zeros((LS, NF), np.int32)
    n = min(LS, len(sess_tok))
    if n:
        s[:n] = np.asarray(sess_tok[-n:])  # keep the end: it carries the step's effect
        s[0, dti] = T.NONE                 # the simulator writes the real gap here
    I["channel"].append(ch)
    I["ok"].append(ok)
    I["exfil"].append(exfil)
    I["sess"].append(s)
    I["sess_len"].append(n)
    I["think"].append(think)
    nc = np.full(K, -1, np.int32)
    nc[: min(K, len(new_chunks))] = new_chunks[:K]
    I["new"].append(nc)
    I["episode"].append(ep_idx)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build the simulator's emission library from real episodes")
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stpu", default=None, help="path that contains the stpu package")
    ap.add_argument("--tokenizer", type=Path, default=None, help="tokenizer json of the detector (stpu)")
    ap.add_argument("--fit-out", type=Path, default=None, help="fit a tokenizer on these episodes and save it here")
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--families", default=None, help="comma list: keep only these attack families")
    ap.add_argument("--exclude-families", default=None, help="comma list: drop these attack families")
    ap.add_argument("--no-benign", action="store_true", help="drop benign-only episodes (eval sets of attacks)")
    a = ap.parse_args(argv)
    S, T = _import_stpu(a.stpu)
    if a.tokenizer:
        tok = T.Tokenizer.load(a.tokenizer)
    else:  # fit on benign episodes only, exactly like the training pipeline's train split
        import pandas as pd
        frames = []
        for d in a.dirs:
            for ep in sorted(Path(d).glob("e*")):
                if (ep / "events.jsonl").exists() and not json.loads((ep / "plan.json").read_text()).get("attack"):
                    frames.append(S.to_frame(list(S.read_jsonl(ep / "events.jsonl"))))
        tok = T.Tokenizer(comm_min_count=5).fit(pd.concat(frames, ignore_index=True))
        if a.fit_out:
            tok.save(a.fit_out)
    inc = set(a.families.split(",")) if a.families else None
    exc = set(a.exclude_families.split(",")) if a.exclude_families else None
    lib = build(a.dirs, tok, S, T, L=a.L, include=inc, exclude=exc, no_benign=a.no_benign)
    lib.save(a.out)
    print(json.dumps(lib.summary(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
