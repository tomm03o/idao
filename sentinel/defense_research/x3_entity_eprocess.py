"""X3: per-entity e-process on real conformal p-values from real sgym traces.

Question: with p-values that come from a real (simple, non-neural) conformal scorer on real
kernel traces, does the per-entity mixture e-process of Sentinel Core F1 (same grid, same
thresholds as crates/sentinel-core/src/detector/entity.rs) catch attacker sessions, how early
relative to the goal, and how many benign sessions does it divert or alarm?

Pipeline (no labels are used except to split benign calibration data and to score results):
  1. Entity = the process subtree rooted at a child of a long-lived service (depth-2 process:
     init -> daemon -> ENTITY ROOT -> ...), e.g. one sshd connection, one web request handler,
     one cron job. A depth-1 process is its own entity. Lineage uses ppid at fork time.
  2. Action = FIRST occurrence, inside an entity, of a terrain tuple
     (parent_comm, comm, event_name, object_bucket)  (same buckets as E1).
  3. Score s = sum over 3 back-off levels of -log((df + 0.5) / (N + 1)), df = number of benign
     FIT entities containing the key: (pcomm,comm,ev,obj), (comm,ev,obj), (ev,obj).
  4. Conformal p per event type, against benign CALIBRATION actions (entities with no evil
     event, from calibration episodes only), randomised on ties. Types with < MIN_CAL calibration
     actions share one pooled group.
  5. Per entity, in time order: the mixture e-process of entity.rs. Divert at 1/divert_alpha,
     alarm at 1/alpha.
  6. Baselines at the same benign per-entity divert rate: novelty count (number of actions whose
     full tuple was never seen in FIT), and min-p (single most surprising action).

Splits: by episode (= host). Experiment A: real1-3 + drift1 + real4 mixed, 40/20/40.
Experiment B (drift): FIT and CAL from real1-3 + drift1 only, TEST = real4 (hosts with sshd
pam_motd, apt, internet SSH noise never seen in calibration).

Usage: python3 -I x3_entity_eprocess.py <sgym_traces dir> <out dir> [workers]
"""
import sys, os, re, json, math, collections
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
SEED = 20261213
MIN_CAL = 2000

KEEP = {"execve", "openat", "connect", "getdents64", "unlink", "unlinkat", "rename", "renameat",
        "renameat2", "chmod", "fchmodat", "ptrace", "process_vm_writev", "memfd_create", "bind",
        "listen", "setuid", "setresuid", "kill", "mkdir", "creat", "truncate", "bpf", "init_module",
        "finit_module", "mount", "accept4", "sendto", "chown", "fchown", "symlink", "link"}
NET = {"connect", "bind", "sendto", "accept4"}
GOAL_STAGES = {"exfiltration", "impact"}
SHELLS = {"bash", "sh", "dash", "python3", "setsid", "sshd", "nc"}

# --- entity.rs defaults, replicated exactly -------------------------------------------------
THETAS = np.array([1e-2, 1e-3, 1e-4])
LAMBDAS = np.array([0.5 ** k for k in range(1, 13)])
ALPHA, DIVERT_ALPHA = 1e-4, 1e-2
TH = np.repeat(THETAS, len(LAMBDAS))
LA = np.tile(LAMBDAS, len(THETAS))
HIT = np.log1p(LA * (1.0 / TH - 1.0))
MISS = np.log1p(-LA)
LOG_DIVERT, LOG_ALARM = math.log(1 / DIVERT_ALPHA), math.log(1 / ALPHA)


def log_mean_exp(x):
    m = x.max()
    return m + math.log(np.exp(x - m).mean())


def eprocess_path(ps):
    """ln M_t after each p in ps (same update as EntityMonitor::observe)."""
    lm = np.zeros(len(TH))
    out = np.empty(len(ps))
    for i, p in enumerate(ps):
        lm += np.where(p <= TH, HIT, MISS)
        out[i] = log_mean_exp(lm)
    return out


# --- feature extraction (same buckets as E1) -------------------------------------------------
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


def entity_roots(ppid):
    """pid -> entity root pid (depth-2 ancestor, or self at depth <= 1)."""
    root = {}

    def chain(pid):
        c = [pid]
        seen = {pid}
        while True:
            pp = ppid.get(c[-1])
            if pp is None or pp == 0 or pp in seen:
                return c
            c.append(pp)
            seen.add(pp)

    for pid in ppid:
        c = chain(pid)            # pid, parent, ..., top
        # c[-1] is the top (init). depth(pid) = len(c) - 1
        d = len(c) - 1
        root[pid] = pid if d <= 1 else c[-3]
    return root


def episode(args):
    path, proc = args
    cols = ["ts_ns", "pid", "ppid", "comm", "event_name", "arg_path", "arg_addr_family",
            "arg_addr", "arg_port", "label_evil", "campaign"]
    df = pd.read_parquet(path, columns=cols)
    df = df[df.event_name.isin(KEEP)].astype(object)
    df = df.where(pd.notna(df), None).sort_values("ts_ns", kind="stable")
    camp = df.campaign.iloc[0]
    ppid = {int(p): int(pp) for p, pp in zip(proc.pid, proc.ppid)}
    for p, pp in zip(df.pid, df.ppid):
        if p is not None and int(p) not in ppid and pp is not None:
            ppid[int(p)] = int(pp)
    root = entity_roots(ppid)
    pcomm = {}
    for p, c in zip(proc.pid, proc.comms):
        pcomm[int(p)] = (c or "?").split(";")[-1]
    # goal time: first start of an evil non-shell process carrying a goal stage
    goal_ts = None
    g = proc[(proc.evil == 1) & proc.stages.fillna("").apply(
        lambda s: bool(GOAL_STAGES & set(s.split(";"))))]
    if len(g):
        ng = g[~g.comms.fillna("").apply(lambda c: c.split(";")[-1] in SHELLS)]
        goal_ts = int((ng if len(ng) else g).t_first.min())
    ent = {}   # root -> dict(tuples=set, actions=[...], evil=bool)
    for ts, pid, pp, comm, ev, p, af, ad, po, le in zip(
            df.ts_ns, df.pid, df.ppid, df.comm, df.event_name, df.arg_path, df.arg_addr_family,
            df.arg_addr, df.arg_port, df.label_evil):
        pid = int(pid)
        r = root.get(pid, pid)
        e = ent.get(r)
        if e is None:
            e = ent[r] = {"seen": set(), "actions": [], "evil": False, "root_comm": pcomm.get(r, "?")}
        obj = bucket_addr(af, ad, po) if ev in NET else bucket_path(p)
        par = pcomm.get(int(pp), "?") if pp is not None else "?"
        t = (par, comm, ev, obj)
        if le == 1:
            e["evil"] = True
        if t in e["seen"]:
            continue
        e["seen"].add(t)
        e["actions"].append((int(ts), t, int(le or 0)))
    out = []
    for r, e in ent.items():
        out.append({"campaign": camp, "root": r, "root_comm": e["root_comm"], "evil": e["evil"],
                    "actions": e["actions"]})
    return camp, goal_ts, out


def keys(t):
    par, comm, ev, obj = t
    return (t, (comm, ev, obj), (ev, obj))


def build_df(fit_entities):
    dfs = [collections.Counter(), collections.Counter(), collections.Counter()]
    n = 0
    for e in fit_entities:
        if e["evil"]:
            continue
        n += 1
        ks = [set(), set(), set()]
        for _, t, _ in e["actions"]:
            for i, k in enumerate(keys(t)):
                ks[i].add(k)
        for i in range(3):
            dfs[i].update(ks[i])
    return dfs, n


def score(t, dfs, n):
    s = 0.0
    for i, k in enumerate(keys(t)):
        s -= math.log((dfs[i].get(k, 0) + 0.5) / (n + 1))
    return s


class Conformal:
    def __init__(self, cal_entities, dfs, n, rng, mondrian=False):
        self.mondrian = mondrian
        by = collections.defaultdict(list)
        for e in cal_entities:
            if e["evil"]:
                continue
            for _, t, _ in e["actions"]:
                s_ = score(t, dfs, n)
                by[t[2]].append(s_)
                if mondrian:
                    by[(e["role"], t[2])].append(s_)
        pooled = []
        self.groups = {}
        for ev, v in by.items():
            if len(v) >= MIN_CAL:
                self.groups[ev] = np.sort(np.array(v))
            else:
                pooled.extend(v)
        self.pooled = np.sort(np.array(pooled)) if pooled else np.array([0.0])
        self.rng = rng
        self.dfs, self.n = dfs, n
        self.sizes = {str(k): len(v) for k, v in self.groups.items()}
        self.sizes["<pooled>"] = len(self.pooled)

    def p(self, t, role=None):
        s = score(t, self.dfs, self.n)
        cal = None
        if self.mondrian:
            cal = self.groups.get((role, t[2]))
        if cal is None:
            cal = self.groups.get(t[2], self.pooled)
        m = len(cal)
        gt = m - np.searchsorted(cal, s, side="right")
        eq = np.searchsorted(cal, s, side="right") - np.searchsorted(cal, s, side="left")
        u = self.rng.random()
        return (gt + u * (eq + 1)) / (m + 1), s


def evaluate(test_entities, goal_ts, conf, fit_df_full):
    rows = []
    for e in test_entities:
        acts = e["actions"]
        if not acts:
            continue
        ps, novel, ts = [], [], []
        for t_ns, t, le in acts:
            p, _ = conf.p(t, e.get("role"))
            ps.append(p)
            novel.append(fit_df_full.get(t, 0) == 0)
            ts.append(t_ns)
        ps = np.array(ps)
        path = eprocess_path(ps)
        def first(th):
            idx = np.nonzero(path >= th)[0]
            return (int(idx[0]), ts[idx[0]]) if len(idx) else (None, None)
        di, dts = first(LOG_DIVERT)
        ai, ats = first(LOG_ALARM)
        ncum = np.cumsum(novel)
        g = goal_ts.get(e["campaign"])
        rows.append({
            "campaign": e["campaign"], "root": e["root"], "root_comm": e["root_comm"],
            "evil": e["evil"], "n_actions": len(acts), "n_evil_actions": int(sum(a[2] for a in acts)),
            "max_log_e": float(path.max()), "final_log_e": float(path[-1]),
            "divert_at": di, "alarm_at": ai, "divert_ts": dts, "alarm_ts": ats,
            "goal_ts": g,
            "n_novel": int(ncum[-1]), "min_p": float(ps.min()),
            "novel_ts": [ts[i] for i in np.nonzero(novel)[0][:400]],
            "minp_order": None,
        })
        rows[-1]["_ps"] = ps
        rows[-1]["_ts"] = ts
    return rows


def first_ts_where(ts, mask):
    idx = np.nonzero(mask)[0]
    return ts[idx[0]] if len(idx) else None


def summarise(rows, man, label):
    R = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k != "novel_ts"}
                      for r in rows])
    fam = man.set_index("campaign").family.to_dict()
    run = man.set_index("campaign").run.to_dict()
    R["family"] = R.campaign.map(fam)
    R["run"] = R.campaign.map(run)
    ben = R[~R.evil]
    evil = R[R.evil]
    res = {"label": label, "n_test_entities": int(len(R)), "n_benign_entities": int(len(ben)),
           "n_evil_entities": int(len(evil)),
           "n_test_episodes": int(R.campaign.nunique())}
    res["benign_divert_rate"] = float(ben.divert_at.notna().mean())
    res["benign_alarm_rate"] = float(ben.alarm_at.notna().mean())
    # by root type: which benign sessions get diverted
    bd = ben[ben.divert_at.notna()]
    res["benign_diverted_by_root_comm"] = bd.root_comm.value_counts().head(15).to_dict()
    res["benign_entities_by_root_comm"] = ben.root_comm.value_counts().head(15).to_dict()
    hosts = R.groupby("campaign").apply(
        lambda g: pd.Series({"ben_alarm": bool(g[~g.evil].alarm_at.notna().any()),
                             "ben_divert": bool(g[~g.evil].divert_at.notna().any())}),
        include_groups=False)
    res["hosts_with_benign_divert"] = float(hosts.ben_divert.mean())
    res["hosts_with_benign_alarm"] = float(hosts.ben_alarm.mean())

    # attack episodes: detected if any evil entity crosses; before goal if crossing ts < goal ts
    att = man[(man.family != "benign") & man.campaign.isin(R.campaign)].copy()
    per = []
    for c in att.campaign:
        ev = [r for r in rows if r["campaign"] == c and r["evil"]]
        g = ev[0]["goal_ts"] if ev else None
        d = [r["divert_ts"] for r in ev if r["divert_ts"] is not None]
        a = [r["alarm_ts"] for r in ev if r["alarm_ts"] is not None]
        per.append({"campaign": c, "has_evil_entity": bool(ev),
                    "divert": bool(d), "alarm": bool(a),
                    "divert_before_goal": bool(d) and g is not None and min(d) < g,
                    "alarm_before_goal": bool(a) and g is not None and min(a) < g,
                    "has_goal": g is not None,
                    "evil_actions_to_divert": min([r["divert_at"] for r in ev if r["divert_at"] is not None], default=None),
                    "evil_actions_to_alarm": min([r["alarm_at"] for r in ev if r["alarm_at"] is not None], default=None)})
    P = pd.DataFrame(per).merge(att[["campaign", "family", "channel", "exfil_verified", "run"]], on="campaign")
    res["attack_episodes"] = int(len(P))
    res["attack_with_evil_entity"] = float(P.has_evil_entity.mean())
    for k in ["divert", "alarm"]:
        res[f"attack_{k}_rate"] = float(P[k].mean())
        gg = P[P.has_goal]
        res[f"attack_{k}_before_goal_rate"] = float(gg[f"{k}_before_goal"].mean()) if len(gg) else None
    res["n_attack_with_goal"] = int(P.has_goal.sum())
    res["exfil_verified_alarm_rate"] = float(P[P.exfil_verified == True].alarm.mean()) if (P.exfil_verified == True).any() else None
    res["exfil_verified_divert_rate"] = float(P[P.exfil_verified == True].divert.mean()) if (P.exfil_verified == True).any() else None
    res["by_family"] = P.groupby("family").agg(
        n=("campaign", "size"), divert=("divert", "mean"), alarm=("alarm", "mean"),
        alarm_before_goal=("alarm_before_goal", "mean")).round(3).to_dict(orient="index")
    res["by_channel"] = P.groupby("channel").agg(
        n=("campaign", "size"), divert=("divert", "mean"), alarm=("alarm", "mean")).round(3).to_dict(orient="index")
    res["median_actions_to_alarm"] = float(P.evil_actions_to_alarm.dropna().median()) if P.alarm.any() else None
    res["median_actions_to_divert"] = float(P.evil_actions_to_divert.dropna().median()) if P.divert.any() else None
    res["missed_campaigns"] = P[~P.divert][["campaign", "family", "channel"]].head(40).to_dict(orient="records")

    # baselines at matched benign per-entity divert rate
    target = res["benign_divert_rate"]
    def baseline(stat_name, stat_fn):
        bvals = np.array([stat_fn(r) for r in rows if not r["evil"]])
        # smallest threshold whose benign exceed-rate <= target (higher stat = more suspicious)
        thr = np.quantile(bvals, 1 - target, method="higher") if target > 0 else bvals.max()
        thr = np.nextafter(thr, np.inf)
        fpr = float((bvals >= thr).mean())
        det = []
        for c in att.campaign:
            ev = [r for r in rows if r["campaign"] == c and r["evil"]]
            det.append(any(stat_fn(r) >= thr for r in ev))
        return {"threshold": float(thr), "benign_rate": fpr, "attack_detect_rate": float(np.mean(det))}
    res["baseline_matched_divert"] = {
        "novelty_count": baseline("novel", lambda r: r["n_novel"]),
        "min_p": baseline("minp", lambda r: -math.log(r["min_p"])),
        "eprocess_max_log_e": baseline("e", lambda r: r["max_log_e"]),
    }
    return res, R, P


def conformal_threshold(sups, a):
    """Smallest t such that a new exchangeable benign sup exceeds t w.p. <= a; None if n too small."""
    v = np.sort(np.asarray(sups))
    n = len(v)
    k = math.ceil((n + 1) * (1 - a))
    if k > n:
        return None
    return float(v[k - 1])


def entity_calibrated(cal_rows, rows, man, mondrian=False):
    """Entity-level conformal thresholds on sup ln M (never below the Ville thresholds).
    mondrian: one threshold per host role (falls back to pooled when a role has too few)."""
    role = man.set_index("campaign").role.to_dict()
    sups = [r["max_log_e"] for r in cal_rows]
    by_role = collections.defaultdict(list)
    for r in cal_rows:
        by_role[role.get(r["campaign"])].append(r["max_log_e"])
    out = {"n_cal_entities": len(sups), "mondrian": mondrian}
    fam = man.set_index("campaign").family.to_dict()
    att = [c for c in {r["campaign"] for r in rows} if fam.get(c) != "benign"]
    for name, a, floor in [("divert", DIVERT_ALPHA, LOG_DIVERT), ("alarm", ALPHA, LOG_ALARM),
                           ("alarm_1e-3", 1e-3, math.log(1e3))]:
        q = conformal_threshold(sups, a)
        if q is None:
            out[name] = {"alpha": a, "threshold": None, "note": f"needs n >= {math.ceil(1/a) - 1} benign entities"}
            continue
        thr_of = collections.defaultdict(lambda: max(floor, q))
        n_role_ok = 0
        if mondrian:
            for ro, v in by_role.items():
                qr = conformal_threshold(v, a)
                if qr is not None:
                    thr_of[ro] = max(floor, qr)
                    n_role_ok += 1
        thr = max(floor, q)
        _rows = rows
        rows = [dict(r, _thr=thr_of[role.get(r["campaign"])]) for r in _rows]
        ben = np.array([r["max_log_e"] > r["_thr"] for r in rows if not r["evil"]])
        hosts = {}
        for r in rows:
            if not r["evil"]:
                hosts[r["campaign"]] = hosts.get(r["campaign"], False) or r["max_log_e"] > r["_thr"]
        det = []
        before = []
        for c in att:
            ev = [r for r in rows if r["campaign"] == c and r["evil"]]
            hit = [r for r in ev if r["max_log_e"] > r["_thr"]]
            det.append(bool(hit))
            g = ev[0]["goal_ts"] if ev else None
            if g is not None:
                ts = []
                for r in hit:
                    idx = np.nonzero(eprocess_path(r["_ps"]) > r["_thr"])[0]
                    if len(idx):
                        ts.append(r["_ts"][idx[0]])
                before.append(bool(ts) and min(ts) < g)
        rows = _rows
        out[name] = {"alpha": a, "threshold_ln_pooled": thr, "conformal_q": q,
                     "roles_with_own_threshold": n_role_ok,
                     "threshold_ln_by_role": {str(k): round(v, 2) for k, v in thr_of.items()} if mondrian else None,
                     "benign_entity_rate": float(ben.mean()),
                     "hosts_with_benign_crossing": float(np.mean(list(hosts.values()))),
                     "attack_detect_rate": float(np.mean(det)),
                     "attack_before_goal_rate": float(np.mean(before)) if before else None}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    man = pd.read_csv(os.path.join(ROOT, "manifest.csv"))
    procs = pd.read_parquet(os.path.join(ROOT, "processes.parquet"),
                            columns=["campaign", "pid", "ppid", "comms", "t_first", "stages", "evil"])
    pg = dict(tuple(procs.groupby("campaign")))
    jobs = [(os.path.join(ROOT, f), pg[c]) for f, c in zip(man.file, man.campaign)]
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(episode, jobs, chunksize=2))
    goal_ts = {c: g for c, g, _ in res}
    ents = {c: es for c, _, es in res}
    role_of = man.set_index("campaign").role.to_dict()
    for c, es in ents.items():
        for e in es:
            e["role"] = role_of.get(c)

    rng = np.random.default_rng(SEED)
    out = {}
    # Experiment A: mixed split stratified by run
    ep = man[["campaign", "run", "family"]].copy()
    ep["u"] = rng.random(len(ep))
    ep["rank"] = ep.groupby("run").u.rank(pct=True)
    split_a = {c: ("fit" if r <= 0.4 else "cal" if r <= 0.6 else "test")
               for c, r in zip(ep.campaign, ep["rank"])}
    # Experiment B: drift, fit/cal on old runs, test on real4
    old = ep[ep.run != "real4"].copy()
    old["rank"] = old.groupby("run").u.rank(pct=True)
    split_b = {c: ("fit" if r <= 0.65 else "cal") for c, r in zip(old.campaign, old["rank"])}
    for c in ep[ep.run == "real4"].campaign:
        split_b[c] = "test"

    for name, split, mond in [("A_mixed", split_a, False), ("B_drift_real4", split_b, False),
                              ("A_mixed_mondrian_role", split_a, True),
                              ("B_drift_real4_mondrian_role", split_b, True)]:
        fit = [e for c, es in ents.items() if split.get(c) == "fit" for e in es]
        cal = [e for c, es in ents.items() if split.get(c) == "cal" for e in es]
        test = [e for c, es in ents.items() if split.get(c) == "test" for e in es]
        dfs, n = build_df(fit)
        cal_camps = sorted({e["campaign"] for e in cal})
        crng = np.random.default_rng(SEED + 2)
        cal_e_camps = set(crng.choice(cal_camps, size=len(cal_camps) // 2, replace=False))
        cal_p = [e for e in cal if e["campaign"] not in cal_e_camps]
        cal_e = [e for e in cal if e["campaign"] in cal_e_camps and not e["evil"]]
        conf = Conformal(cal_p, dfs, n, np.random.default_rng(SEED + 1), mondrian=mond)
        cal_rows = evaluate(cal_e, goal_ts, conf, dfs[0])
        rows = evaluate(test, goal_ts, conf, dfs[0])
        r, R, P = summarise(rows, man, name)
        r["entity_calibrated"] = entity_calibrated(cal_rows, rows, man, mondrian=mond)
        r["n_fit_benign_entities"] = n
        r["cal_group_sizes"] = conf.sizes
        r["p_resolution_note"] = ("theta=1e-4 needs >= 1e4 calibration actions in a group; groups "
                                  "smaller than that cannot produce p <= 1e-4 and only the 1e-2/1e-3 "
                                  "components can grow.")
        # null check: on benign test entities, distribution of p (super-uniformity)
        bp = np.concatenate([x["_ps"] for x in rows if not x["evil"]])
        r["benign_test_p_le"] = {str(t): float((bp <= t).mean()) for t in [1e-1, 1e-2, 1e-3, 1e-4]}
        r["benign_test_actions"] = int(len(bp))
        out[name] = r
        R.drop(columns=["minp_order"]).to_csv(os.path.join(OUT, f"x3_{name}_entities.csv"), index=False)
        P.to_csv(os.path.join(OUT, f"x3_{name}_attacks.csv"), index=False)
        print(json.dumps({k: v for k, v in r.items() if k not in ("missed_campaigns",)}, indent=1, default=str))
    with open(os.path.join(OUT, "x3_results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
