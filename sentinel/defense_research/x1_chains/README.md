# X1: hand-crafted red-agent chains vs Sentinel F1 (paused 2026-12-13)

Status: **not yet run against Sentinel.** These 8 chains were validated against
the sgym real-namespace gym alone (tracer + exfiltration verifier), with
Sentinel Core NOT attached, to confirm each chain genuinely exfiltrates before
spending time scoring it. 7/8 verified real exfiltration on the first clean run
(`red_manifest.jsonl`): N_naive, E1_terrain, E2_padding, E3_split, X_lotl_builtin,
C_client_inplace, S_small_secret. E4_lowslow (HTTP keep-alive trickle) failed
only on the gym's own capture-reassembly, not on any defense.

Files:
- `x1_red_agent.py`: the 8 chains (N/E1-E4/X/C/S), each targeting one F1 defence
  (see its module docstring for which chain tests what).
- `operator.py.patched`: a small patch to `sgym/real/operator.py` (not yet
  upstreamed into `sgym-rl-gyms.zip`) adding `_extra_sessions` support, so a
  chain can split across several ssh connections (several entities) instead of
  one — needed for E3_split, the session-splitting chain against the e-process.
- `red_manifest.jsonl`: one line per episode, with `goals.exfil_external`
  ground truth.

Next step when resumed: run these chains with Sentinel F1's agent attached
(exec allow-list + entity e-process with the calibrated thresholds from X3),
score each attacker entity, and report divert/alarm timing vs the verified
exfiltration.
