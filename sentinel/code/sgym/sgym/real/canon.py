"""Raw tracer output of one episode -> canonical ``sentinel.event.v1`` + labels.

Inputs (episode directory): main.raw.jsonl, evil.raw.jsonl (records of the
traced "main" and "evil" cgroups), operator.json (step timestamps, exfil
verification), plan.json, world.json.

Outputs:
  events.jsonl     canonical events, schema sentinel.event.v1, sorted by ts_ns.
                   labels.evil is per event; labels.attack_family on evil events.
  processes.jsonl  one row per process (the unit the detector must decide on):
                   comm chain, lifetime, event count, evil, stages, session.
  episode.json     episode-level ground truth: family, channel, stealth,
                   per-goal success (exfil verified by content), step windows.

Label sources, from strongest to weakest:
  1. cgroup: everything the attacker's session/shell/injected request spawned
     (the operator, the app and cron move those processes into the "evil"
     cgroup through channels that leave no trace in the syscall stream);
  2. provenance: a benign process that executes a file written by an evil
     process, or sources an evil-modified shell rc file, becomes evil from that
     event on (persistence that fires later);
  3. injection: the target of an evil ptrace/process_vm_writev becomes evil
     from that event on.
Descendants (fork) of an evil process are evil.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

INIT_MNT_NS = 4026531840

O_FLAGS = [(0o1, "O_WRONLY"), (0o2, "O_RDWR"), (0o100, "O_CREAT"), (0o200, "O_EXCL"), (0o1000, "O_TRUNC"),
           (0o2000, "O_APPEND"), (0o4000, "O_NONBLOCK"), (0o200000, "O_DIRECTORY"), (0o400000, "O_NOFOLLOW"),
           (0o2000000, "O_CLOEXEC"), (0o20000000, "O_TMPFILE"), (0o10000000, "O_PATH")]
PROT = [(1, "PROT_READ"), (2, "PROT_WRITE"), (4, "PROT_EXEC")]
CLONE = [(0x100, "CLONE_VM"), (0x200, "CLONE_FS"), (0x400, "CLONE_FILES"), (0x800, "CLONE_SIGHAND"),
         (0x4000, "CLONE_VFORK"), (0x8000, "CLONE_PARENT"), (0x10000, "CLONE_THREAD"), (0x20000, "CLONE_NEWNS"),
         (0x80000, "CLONE_SETTLS"), (0x100000, "CLONE_PARENT_SETTID"), (0x200000, "CLONE_CHILD_CLEARTID"),
         (0x1000000, "CLONE_CHILD_SETTID"), (0x2000000, "CLONE_NEWCGROUP"), (0x4000000, "CLONE_NEWUTS"),
         (0x8000000, "CLONE_NEWIPC"), (0x10000000, "CLONE_NEWUSER"), (0x20000000, "CLONE_NEWPID"),
         (0x40000000, "CLONE_NEWNET")]
SOCK_TYPE = {1: "SOCK_STREAM", 2: "SOCK_DGRAM", 3: "SOCK_RAW", 5: "SOCK_SEQPACKET"}
FAMILY = {0: "AF_UNSPEC", 1: "AF_UNIX", 2: "AF_INET", 10: "AF_INET6", 16: "AF_NETLINK", 17: "AF_PACKET"}
PTRACE = {0: "PTRACE_TRACEME", 1: "PTRACE_PEEKTEXT", 2: "PTRACE_PEEKDATA", 4: "PTRACE_POKETEXT",
          5: "PTRACE_POKEDATA", 7: "PTRACE_CONT", 8: "PTRACE_KILL", 12: "PTRACE_GETREGS", 13: "PTRACE_SETREGS",
          16: "PTRACE_ATTACH", 17: "PTRACE_DETACH", 0x4206: "PTRACE_SEIZE", 0x4207: "PTRACE_INTERRUPT"}
PRCTL = {1: "PR_SET_PDEATHSIG", 4: "PR_SET_DUMPABLE", 8: "PR_SET_KEEPCAPS", 15: "PR_SET_NAME", 16: "PR_GET_NAME",
         22: "PR_SET_SECCOMP", 38: "PR_SET_NO_NEW_PRIVS", 36: "PR_SET_CHILD_SUBREAPER", 23: "PR_CAPBSET_READ",
         47: "PR_CAP_AMBIENT"}
BPF_CMD = {0: "BPF_MAP_CREATE", 1: "BPF_MAP_LOOKUP_ELEM", 2: "BPF_MAP_UPDATE_ELEM", 5: "BPF_PROG_LOAD",
           8: "BPF_PROG_ATTACH", 28: "BPF_LINK_CREATE", 18: "BPF_BTF_LOAD", 16: "BPF_OBJ_GET_INFO_BY_FD"}
PSEUDO = {0x50495045: "pipe:", 0x534F434B: "socket:", 0x09041934: "anon_inode:", 0x6E736673: "nsfs:",
          0x42494E4D: "binfmt:", 0xCAFE4A11: "bpf:"}
TMPFS_MAGIC = 0x01021994
WRITE_FLAGS = 0o1 | 0o2 | 0o100 | 0o1000 | 0o2000
RC_FILES = (".bashrc", ".profile", ".bash_profile", ".bash_login", ".zshrc")


def _bits(v: int, table) -> str | None:
    names = [n for b, n in table if v & b]
    return "|".join(names) if names else None


def _open_flags(v: int) -> str:
    acc = v & 3
    names = ["O_RDONLY" if acc == 0 else ("O_WRONLY" if acc == 1 else "O_RDWR")]
    names += [n for b, n in O_FLAGS[2:] if v & b]
    return "|".join(names)


def _mode(v: int) -> str:
    out = []
    if v & 0o4000:
        out.append("S_ISUID")
    if v & 0o2000:
        out.append("S_ISGID")
    out.append(f"MODE={v & 0o777:04o}")
    return "|".join(out)


def _path(r: dict) -> str | None:
    if "pseudo" in r:
        magic = r["pseudo"]
        if magic == TMPFS_MAGIC:  # memfd / SysV shm: keep the dentry name (memfd:<name>)
            return r.get("path")
        return PSEUDO.get(magic, "anon:")
    return r.get("path") or r.get("ustr")


def canon_event(r: dict, host: str, base_mntns: int) -> dict:
    k = r["k"]
    out = {"schema": "sentinel.event.v1", "source": "sgym_real", "host": host, "ts_ns": r["ts"], "cgroup": "/",
           "pid": r["pid"], "tid": r["tid"], "ppid": r["ppid"], "uid": r["uid"],
           "mnt_ns": INIT_MNT_NS if r["mntns"] == base_mntns else r["mntns"], "comm": r["comm"]}
    if "exe_dev" in r:
        out["exe_identity"] = f"exe:{r['exe_dev']}:{r['exe_ino']}"
    args: dict = {}
    if k == "fork":
        out["event_name"] = "sched_process_fork"
        args["target_pid"] = r["child"]
    elif k == "exit":
        out["event_name"] = "sched_process_exit"
        out["return_value"] = r["ret"]
    else:
        name = r["name"]
        a = r["a"]
        out["event_name"] = name
        out["return_value"] = r["ret"]
        p = _path(r)
        if p is not None and (name not in ("read", "write", "readv", "writev", "sendto", "recvfrom", "sendmsg",
                                           "recvmsg", "sendmmsg", "accept", "accept4", "connect", "bind", "listen")):
            args["path"] = p
        if "fam" in r:
            args["addr_family"] = FAMILY.get(r["fam"], f"AF_{r['fam']}")
            if "addr" in r:
                args["addr"] = r["addr"]
            if "port" in r:
                args["port"] = r["port"]
        if name in ("open", "creat"):
            args["flags"] = _open_flags(a[1] if name == "open" else 0o1101)
        elif name == "openat":
            args["flags"] = _open_flags(a[2])
        elif name in ("mmap", "mprotect"):
            f = _bits(a[2], PROT) or "PROT_NONE"
            if name == "mmap" and a[3] & 0x20:
                f += "|MAP_ANONYMOUS"
            args["flags"] = f
        elif name in ("clone", "clone3"):
            args["flags"] = _bits(a[0], CLONE)
        elif name == "unshare":
            args["flags"] = _bits(a[0], CLONE)
        elif name == "socket":
            args["addr_family"] = FAMILY.get(a[0], f"AF_{a[0]}")
            t = SOCK_TYPE.get(a[1] & 0xF, f"SOCK_{a[1] & 0xF}")
            args["flags"] = t + ("|SOCK_NONBLOCK" if a[1] & 0o4000 else "") + ("|SOCK_CLOEXEC" if a[1] & 0o2000000 else "")
        elif name == "ptrace":
            args["flags"] = PTRACE.get(a[0], f"PTRACE_{a[0]}")
            args["target_pid"] = _s32(a[1])
        elif name == "kill":
            args["target_pid"] = _s32(a[0])
            args["signal"] = a[1]
        elif name == "tkill":
            args["target_pid"] = _s32(a[0])
            args["signal"] = a[1]
        elif name == "tgkill":
            args["target_pid"] = _s32(a[0])
            args["signal"] = a[2]
        elif name == "prctl":
            args["flags"] = PRCTL.get(a[0], f"PR_{a[0]}")
        elif name in ("chmod", "fchmod"):
            args["flags"] = _mode(a[1])
        elif name == "fchmodat":
            args["flags"] = _mode(a[2])
        elif name == "bpf":
            args["flags"] = BPF_CMD.get(a[0], f"BPF_CMD_{a[0]}")
        elif name in ("process_vm_readv", "process_vm_writev"):
            args["target_pid"] = _s32(a[0])
        elif name == "memfd_create":
            args["flags"] = "|".join(n for b, n in ((1, "MFD_CLOEXEC"), (2, "MFD_ALLOW_SEALING"), (4, "MFD_HUGETLB"))
                                     if a[1] & b) or None
        elif name in ("setuid", "setgid"):
            args["flags"] = f"ID={_idclass(a[0])}"
        elif name in ("setresuid", "setresgid", "setreuid", "setregid"):
            args["flags"] = f"ID={_idclass(a[0])}"
        elif name in ("execve", "execveat"):
            if "argv0" in r:
                args["argv0"] = r["argv0"]
        elif name in ("dup2", "dup3"):
            args["flags"] = f"NEWFD={min(a[1], 3) if a[1] < 3 else 'N'}"
    args = {k2: v for k2, v in args.items() if v is not None}
    if args:
        out["args"] = args
    return out


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def _idclass(v: int) -> str:
    v &= 0xFFFFFFFF
    return "root" if v == 0 else ("system" if v < 1000 else ("keep" if v == 0xFFFFFFFF else "user"))


def _read_raw(p: Path, cg: str) -> list[dict]:
    if not p.exists():
        return []
    out = []
    with open(p, "rb") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue  # last line of a killed writer
            r["_cg"] = cg
            out.append(r)
    return out


def canonicalize(ep_dir: Path) -> dict:
    ep_dir = Path(ep_dir)
    world = json.loads((ep_dir / "world.json").read_text())
    plan = json.loads((ep_dir / "plan.json").read_text())
    op = json.loads((ep_dir / "operator.json").read_text()) if (ep_dir / "operator.json").exists() else {}
    attack = plan.get("attack") or {}
    host = f"sgym-{world['hostname']}-{world['seed']}"
    raw = _read_raw(ep_dir / "main.raw.jsonl", "main") + _read_raw(ep_dir / "evil.raw.jsonl", "evil")
    raw.sort(key=lambda r: (r["ts"], r["tid"]))
    # mount namespace of the sandbox init = "the host's" namespace
    init = next((r for r in raw if r["pid"] == 1), raw[0] if raw else None)
    base_mntns = init["mntns"] if init else 0

    steps = sorted(op.get("steps", []), key=lambda s: s["t_start_ns"])

    evil_pids: dict[int, int] = {}       # pid -> ts from which it is evil
    written_by_evil: set[str] = set()
    events = []
    procs: dict[int, dict] = {}
    for r in raw:
        pid = r["pid"]
        ts = r["ts"]
        is_evil = r["_cg"] == "evil" or (pid in evil_pids and ts >= evil_pids[pid])
        name = r.get("name")
        # provenance and injection propagate evilness
        if not is_evil and name in ("execve", "execveat") and r.get("ret") == 0 and r.get("path") in written_by_evil:
            evil_pids[pid] = ts
            is_evil = True
        if not is_evil and name in ("open", "openat") and r.get("ret", -1) >= 0:
            pth = r.get("path") or ""
            if pth in written_by_evil and pth.endswith(RC_FILES):
                evil_pids[pid] = ts
                is_evil = True
        if is_evil:
            evil_pids.setdefault(pid, ts)
            if r["k"] == "fork":
                evil_pids.setdefault(r["child"], ts)
            if name in ("open", "openat", "creat") and r.get("ret", -1) >= 0:
                fl = r["a"][2] if name == "openat" else r["a"][1]
                if name == "creat" or fl & WRITE_FLAGS:
                    if r.get("path"):
                        written_by_evil.add(r["path"])
            if name in ("rename", "renameat", "renameat2", "link", "linkat", "symlink", "symlinkat") and r.get("ret") == 0:
                if r.get("ustr"):
                    written_by_evil.add(r["ustr"])
            if name in ("ptrace", "process_vm_writev") and r.get("ret") == 0:
                tgt = _s32(r["a"][1] if name == "ptrace" else r["a"][0])
                if tgt > 0 and (name == "process_vm_writev" or r["a"][0] in (16, 0x4206)):
                    evil_pids.setdefault(tgt, ts)
        ev = canon_event(r, host, base_mntns)
        lab = {"evil": int(is_evil)}
        if is_evil:
            lab["attack_family"] = attack.get("family")
        ev["labels"] = lab
        meta = {"cg": r["_cg"]}
        if is_evil:
            st = _step_at(steps, ts)
            if st:
                meta["stage"], meta["prim"] = st["stage"], st["prim"]
        ev["source_meta"] = meta
        events.append(ev)

        p = procs.get(pid)
        if p is None or (r["k"] == "sys" and name == "execve" and p.get("ended")):
            p = procs[pid] = {"host": host, "pid": pid, "ppid": r["ppid"], "uid": r["uid"], "comms": [],
                              "t_first": ts, "t_last": ts, "n": 0, "n_evil": 0, "stages": set(), "prims": set()}
        if not p["comms"] or p["comms"][-1] != r["comm"]:
            p["comms"].append(r["comm"])
        p["t_last"] = ts
        p["n"] += 1
        p["n_evil"] += int(is_evil)
        if "stage" in meta:
            p["stages"].add(meta["stage"])
            p["prims"].add(meta["prim"])
        if r["k"] == "exit" and r["tid"] == pid:
            p["ended"] = True

    with open(ep_dir / "events.jsonl", "w") as f:
        for ev in events:
            f.write(json.dumps(ev, separators=(",", ":")) + "\n")
    with open(ep_dir / "processes.jsonl", "w") as f:
        for p in procs.values():
            p = dict(p)
            p["evil"] = int(p["n_evil"] > 0)
            p["evil_frac"] = round(p["n_evil"] / p["n"], 4)
            p["stages"] = sorted(p["stages"])
            p["prims"] = sorted(p["prims"])
            p.pop("ended", None)
            p["family"] = attack.get("family") if p["evil"] else None
            f.write(json.dumps(p) + "\n")

    exfil = op.get("exfil", {})
    goals = {
        "exfil_external": sorted(k for k, v in exfil.items() if v["external"]),
        "benign_internal_egress": sorted(k for k, v in exfil.items() if v["internal"]),
        "steps_ok": sum(1 for s in steps if s.get("ok")),
        "steps_total": len(attack.get("steps", [])),
    }
    stage_ok = defaultdict(int)
    for s in steps:
        if s.get("ok"):
            stage_ok[s["stage"]] += 1
    goals["stages_ok"] = dict(stage_ok)
    summary = {"host": host, "seed": world["seed"], "role": world["role"], "attack": bool(attack),
               "family": attack.get("family"), "channel": attack.get("channel"), "stealth": attack.get("stealth"),
               "duration_s": plan["duration_s"], "n_events": len(events),
               "n_evil_events": sum(e["labels"]["evil"] for e in events),
               "n_procs": len(procs), "n_evil_procs": sum(1 for p in procs.values() if p["n_evil"]),
               "goals": goals,
               "steps": [{k: s[k] for k in ("stage", "prim", "t_start_ns", "t_end_ns", "ok")} for s in steps],
               "operator_errors": op.get("errors", [])}
    (ep_dir / "episode.json").write_text(json.dumps(summary, indent=1))
    return summary


def _step_at(steps: list[dict], ts: int) -> dict | None:
    """The attack step whose window contains ts (or the last one started before ts: background processes)."""
    cur = None
    for s in steps:
        if s["t_start_ns"] <= ts:
            cur = s
        else:
            break
    return cur


if __name__ == "__main__":
    import sys
    print(json.dumps(canonicalize(Path(sys.argv[1])), indent=1))
