# Forensic review of Gemini's Stage A v2 vs Stage A v1 (2026-12-13/14)

Forward-only evaluations (no training). Env: WSL venv with JAX CUDA; paths are hard-coded to the local machine
(lab = `.../scratch/sentinel-stage-a-lab`, windows = `.../vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run/data`).
Run order: `forward_dump.py` -> `analyze.py` -> `autopsy.py`/`extra.py` -> `hidden_dump.py` -> `probe*.py`;
gym: `gym_tok.py` -> `hidden_gym.py` -> `probe_gym.py`.

Reports (reports/): 1 pooled replication + per-host AUROC + length confound + duplicates; 2 autopsy (fields, misses, FPs, host effect);
3 event-level composition + paired bootstrap v2-v1; 4-5 window probes; 6-7 cross-campaign and process-level leave-one-host-out probe;
8 gym leave-one-family-out and BETH<->gym transfer.

Key results
- Replicates Gemini's numbers exactly (v1 raw max 0.7666, v2 eproc 0.8529).
- Within host 217 (119 evil/70 benign) unsupervised AUROC: v1 0.51-0.58, v2 0.61-0.67. Host 105: 0.86-0.94. Host 4 (6 evil): 0.81-0.95.
- Event-level AUROC 0.97-0.99: 94% of evil events on host 217, 89% from one process (connect flood).
- eproc is length-confounded (rho -0.64; within-length-decile AUROC 0.66, v1 0.48). 41/148 evil are exact (event,comm) duplicates of benign.
- Linear probe on frozen states, process-level leave-one-host-out: 217 v1 0.80 / v2 0.77, 105 ~0.98, host 4 ~1.0.
- Gym leave-one-family-out 0.97-1.00, gym->gym2 0.98-1.00, but BETH<->gym transfer 0.4-0.93 (v2 worse than v1): no cross-source generalisation.
- THEIA not tested (events are not eBPF syscalls; BETH tokenizer maps them to UNK).
