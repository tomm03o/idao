"""Re-run exfil verification on finished episodes from their saved captures.

For episodes recorded before a verifier or needle fix: rebuilds the captures, recomputes the ssh-key
needles from the key pool, runs operator.verify_exfil and rewrites operator.json["exfil"] and the
exfil goals in episode.json. Event labels do not depend on it and are left as they are.

    python -m sgym.real.reverify RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .operator import Capture, verify_exfil
from .world import ssh_key_needles


def reverify(ep: Path) -> tuple[list[str], list[str]]:
    op = json.loads((ep / "operator.json").read_text())
    world = json.loads((ep / "world.json").read_text())
    plan = json.loads((ep / "plan.json").read_text())
    caps = []
    for m in op.get("captures", []):
        c = Capture(m["id"], m["proto"], m["src"], m["dst"], m["port"])
        f = ep / "captures" / f"{m['id']}.bin"
        if f.exists():
            c.buf = bytearray(f.read_bytes())
        caps.append(c)
    # DNS datagrams used to be one capture each: verify_exfil joins all udp captures in order anyway
    for s in world["secrets"]:
        if s["kind"] == "ssh_key" and s["owner"] in world.get("keys", {}):
            s["needles"] = ssh_key_needles(Path(world["keys"][s["owner"]]).read_text())
    old = sorted(k for k, v in op.get("exfil", {}).items() if v["external"])
    op["exfil"] = verify_exfil(caps, world["secrets"], plan, world)
    (ep / "operator.json").write_text(json.dumps(op))
    new = sorted(k for k, v in op["exfil"].items() if v["external"])
    summ = json.loads((ep / "episode.json").read_text())
    summ["goals"]["exfil_external"] = new
    summ["goals"]["benign_internal_egress"] = sorted(k for k, v in op["exfil"].items() if v["internal"])
    (ep / "episode.json").write_text(json.dumps(summ))
    return old, new


def main(argv=None) -> int:
    runs = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    n = changed = gained = 0
    for run in runs:
        for ep in sorted(run.glob("e*")):
            if not (ep / "operator.json").exists() or not (ep / "world.json").exists():
                continue
            old, new = reverify(ep)
            n += 1
            changed += old != new
            gained += bool(new) and not old
    print(json.dumps({"episodes": n, "changed": changed, "newly_verified_exfil": gained}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
