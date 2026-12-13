"""E1: goal-implied footprint on real sgym traces.

For every episode, map each event to a terrain tuple
  (parent_comm, comm, event_name, object_bucket)
and ask: does the attacker's activity contain tuples that NO benign activity of the same
host role ever produced in other episodes (5-fold split by episode)? Split the attacker's
novel tuples by kill-chain stage (recon vs goal stages) to test whether the goal itself
forces a footprint even when recon is minimal.
"""
import sys, re, os, json, collections
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = sys.argv[1]
OUT = sys.argv[2]
KEEP = {"execve", "openat", "connect", "getdents64", "unlink", "unlinkat", "rename", "renameat",
        "renameat2", "chmod", "fchmodat", "ptrace", "process_vm_writev", "memfd_create", "bind",
        "listen", "setuid", "setresuid", "kill", "mkdir", "creat", "truncate", "bpf", "init_module",
        "finit_module", "mount", "accept4", "sendto", "chown", "fchown", "symlink", "link"}
GOAL = {"exfiltration", "impact", "cred_access", "lateral", "collection", "persistence", "c2",
        "privesc", "injection", "evasion"}

def bucket_path(p):
    if p is None:
        return ""
    p = re.sub(r"^/home/[^/]+", "/home/U", p)
    p = re.sub(r"^/root", "/home/U", p)
    p = re.sub(r"/proc/\d+", "/proc/N", p)
    p = re.sub(r"/run/sgym/[^/]+", "/run/sgym/E", p)
    p = re.sub(r"\d+", "N", p)
    p = re.sub(r"[0-9a-f]{8,}", "H", p)
    parts = p.split("/")
    ext = os.path.splitext(parts[-1])[1] if len(parts) > 4 else ""
    return "/".join(parts[:4]) + ("/*" + ext if len(parts) > 4 else "")

def bucket_addr(fam, addr, port):
    if fam is None:
        return ""
    a = str(addr)
    if a.startswith("127.") or a == "::1":
        cls = "lo"
    elif re.match(r"^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)", a):
        cls = "int"
    elif fam in ("AF_UNIX", "unix", "1"):
        cls = "unix"
    else:
        cls = "ext"
    p = "" if port is None else int(port)
    return f"{fam}:{cls}:{p}"

def episode(path):
    cols = ["pid", "ppid", "comm", "event_name", "arg_path", "arg_addr_family", "arg_addr",
            "arg_port", "label_evil", "campaign", "ts_ns"]
    df = pd.read_parquet(path, columns=cols).astype(object)
    df = df.where(pd.notna(df), None)
    camp = df.campaign.iloc[0]
    pcomm = df.drop_duplicates("pid").set_index("pid").comm.to_dict()
    df = df[df.event_name.isin(KEEP)]
    ben, evil = set(), collections.defaultdict(set)
    for pid, ppid, comm, ev, p, af, ad, po, le in zip(df.pid, df.ppid, df.comm, df.event_name,
                                                      df.arg_path, df.arg_addr_family, df.arg_addr,
                                                      df.arg_port, df.label_evil):
        obj = bucket_addr(af, ad, po) if ev in ("connect", "bind", "sendto", "accept4") else bucket_path(p)
        t = (pcomm.get(ppid, "?"), comm, ev, obj)
        if le == 1:
            evil[pid].add(t)
        else:
            ben.add(t)
    return camp, ben, {int(k): v for k, v in evil.items()}

if __name__ == "__main__":
    man = pd.read_csv(os.path.join(ROOT, "manifest.csv"))
    procs = pd.read_parquet(os.path.join(ROOT, "processes.parquet"),
                            columns=["campaign", "pid", "stages", "evil"])
    stage_of = {(c, int(p)): (s or "") for c, p, s in zip(procs.campaign, procs.pid, procs.stages)}
    files = [os.path.join(ROOT, f) for f in man.file]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(episode, files, chunksize=4))
    B = {c: b for c, b, _ in res}
    E = {c: e for c, _, e in res}
    man = man.set_index("campaign")
    rng = np.random.default_rng(0)
    camps = np.array(man.index)
    fold = dict(zip(camps, rng.integers(0, 5, len(camps))))
    rows = []
    for role in man.role.unique():
        rc = [c for c in camps if man.loc[c, "role"] == role]
        for k in range(5):
            train = [c for c in rc if fold[c] != k]
            dic = collections.Counter()
            for c in train:
                dic.update(B[c])
            for c in [c for c in rc if fold[c] == k]:
                ben_novel = sum(1 for t in B[c] if t not in dic)
                recon_n, goal_n, evil_n = set(), set(), set()
                for pid, ts in E[c].items():
                    st = set(stage_of.get((c, pid), "").split(";")) - {""}
                    for t in ts:
                        if t in dic:
                            continue
                        evil_n.add(t)
                        if st & GOAL:
                            goal_n.add(t)
                        elif "recon" in st:
                            recon_n.add(t)
                rows.append(dict(campaign=c, role=role, family=man.loc[c, "family"],
                                 channel=man.loc[c, "channel"], stealth=man.loc[c, "stealth"],
                                 n_train_eps=len(train), benign_novel=ben_novel,
                                 evil_novel=len(evil_n), recon_novel=len(recon_n),
                                 goal_novel=len(goal_n),
                                 evil_tuples=sum(len(v) for v in E[c].values())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    att = out[out.family != "benign"]
    ben = out[out.family == "benign"]
    print("episodes", len(out), "attack", len(att), "benign", len(ben))
    print("benign episodes: novel tuples from benign activity: median %.0f, p90 %.0f" %
          (ben.benign_novel.median(), ben.benign_novel.quantile(.9)))
    print("attack episodes: benign-activity novel median %.0f" % att.benign_novel.median())
    print("attack: frac with >=1 attacker novel tuple %.3f" % (att.evil_novel > 0).mean())
    print("attack: frac with >=1 GOAL-stage novel tuple %.3f" % (att.goal_novel > 0).mean())
    print("attack: frac with >=1 RECON-stage novel tuple %.3f" % (att.recon_novel > 0).mean())
    print("attack: attacker novel median %.0f p10 %.0f min %d" %
          (att.evil_novel.median(), att.evil_novel.quantile(.1), att.evil_novel.min()))
    att = att.assign(sq=pd.qcut(att.stealth, 4, labels=["q1 low", "q2", "q3", "q4 high"]))
    print(att.groupby("sq", observed=True)[["evil_novel", "goal_novel", "recon_novel"]].median())
    print(att.groupby("family")[["evil_novel", "goal_novel"]].agg(["median", "min"]))
    print(att.groupby("channel")[["evil_novel", "goal_novel"]].agg(["median", "min"]))
