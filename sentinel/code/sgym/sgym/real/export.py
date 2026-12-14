"""Export real gym episodes as stpu-canonical Parquet for detector research.

One Parquet file per episode (zstd), columns = stpu.schema.COLUMNS in that order, plus
  campaign   episode id: one independent attack campaign (or benign-only run) on one host
  run        name of the gym run the episode came from
Every episode has its own procedurally generated host (users, secrets, services, app), so
`host` is unique per episode and host-level splits are campaign-level splits.

Labels (from canon.py): label_evil per event (cgroup of the attacker + provenance: exec of
attacker-written files, rc files the attacker modified, ptrace/process_vm_writev injection,
fork inheritance); label_attack_family on evil events. Process-level ground truth is in
processes.parquet (one row per (campaign, pid)), episode-level in manifest.csv.

    python -m sgym.real.export --stpu PATH --out DIR RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _episode(args):
    ep_dir, run, out, stpu = args
    sys.path.insert(0, stpu)
    import pandas as pd
    from stpu import schema as S
    ep_dir, out = Path(ep_dir), Path(out)
    dst = out / run / f"{ep_dir.name}.parquet"
    summ = json.loads((ep_dir / "episode.json").read_text())
    if not dst.exists():
        df = S.to_frame(list(S.read_jsonl(ep_dir / "events.jsonl")))
        df["campaign"] = ep_dir.name
        df["run"] = run
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        df.to_parquet(tmp, compression="zstd", index=False)
        tmp.rename(dst)
    procs = [json.loads(l) for l in open(ep_dir / "processes.jsonl")]
    for p in procs:
        p["campaign"] = ep_dir.name
        p["run"] = run
    g = summ.get("goals") or {}
    world = json.loads((ep_dir / "world.json").read_text()) if (ep_dir / "world.json").exists() else {}
    op = json.loads((ep_dir / "operator.json").read_text()) if (ep_dir / "operator.json").exists() else {}
    row = {"campaign": ep_dir.name, "run": run, "file": f"{run}/{dst.name}", "host": summ.get("host"),
           "role": summ.get("role"), "family": summ.get("family") or "benign", "channel": summ.get("channel"),
           "stealth": summ.get("stealth"), "n_events": summ.get("n_events"), "n_evil_events": summ.get("n_evil_events"),
           "n_procs": len(procs), "n_evil_procs": sum(1 for p in procs if p.get("evil")),
           "exfil_verified": bool(g.get("exfil_external")),
           "benign_internal_egress": bool(g.get("benign_internal_egress")),
           "prims": ";".join(s["prim"] for s in summ.get("steps", [])),
           # server background present on this host (absent fields = episode recorded before it existed)
           "ssh_pam_motd": bool(world.get("ssh_pam")), "ssh_password_auth": bool(world.get("ssh_password")),
           "apt_period_min": int(world.get("apt_period_min") or 0),
           "internet_ssh_attempts": int(sum(n.get("tries", 0) for n in op.get("ssh_noise", [])))}
    return row, procs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stpu", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    jobs = []
    for run in a.runs:
        for ep in sorted(run.glob("e*")):
            if (ep / "events.jsonl").exists() and (ep / "episode.json").exists():
                jobs.append((str(ep), run.name, str(a.out), a.stpu))
    rows, procs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for r, p in ex.map(_episode, jobs, chunksize=4):
            rows.append(r)
            procs.extend(p)
    import pandas as pd
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    pf = pd.DataFrame(procs)
    for c in ("comms", "stages", "prims"):
        if c in pf:
            pf[c] = pf[c].apply(lambda v: ";".join(map(str, v)) if isinstance(v, list) else v)
    pf.to_parquet(a.out / "processes.parquet", compression="zstd", index=False)
    print(json.dumps({"episodes": len(rows), "events": int(sum(r["n_events"] or 0 for r in rows)),
                      "attack_campaigns": sum(1 for r in rows if r["family"] != "benign"),
                      "processes": len(procs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
