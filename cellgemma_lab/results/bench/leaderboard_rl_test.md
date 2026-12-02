# RL adapters vs CellGemma — held-out test perturbations

K562 CRISPRi, 21 perturbations.

| benchmark | metric | cellgemma_dense_readout | rl_r16 | rl_r16_kg | rl_r16_kg_target | rl_r16_kg_target05 | control_shuffled_perturbation |
|---|---|---|---|---|---|---|---|
| B1_specific_response | spearman_all | 0.094 | 0.177 | 0.168 | 0.120 | 0.171 | 0.015 |
| B1_specific_response | spearman_top200 | 0.072 | 0.288 | 0.316 | 0.144 | 0.299 | 0.005 |
| B2_direction_top50 | up_correct | 0.617 | 0.727 | 0.743 | 0.632 | 0.735 | 0.490 |
| B2_direction_top50 | down_correct | 0.556 | 0.676 | 0.698 | 0.589 | 0.675 | 0.477 |
| B2_direction_top50 | base_rate_up | 0.485 | 0.485 | 0.485 | 0.485 | 0.485 | 0.485 |
| B2_direction_top50 | balanced | 0.587 | 0.701 | 0.720 | 0.610 | 0.705 | 0.483 |
| B3_effect_enrichment | effect_ratio | 1.957 | 3.011 | 3.125 | 2.224 | 3.014 | 0.560 |
| B4_self_knockdown | n_tested | 19 | 19 | 19 | 19 | 19 | 19 |
| B4_self_knockdown | median_rank_pct | 0.006 | 0.009 | 0.029 | 0.002 | 0.014 | 0.350 |
| B4_self_knockdown | frac_top1pct | 0.526 | 0.526 | 0.368 | 0.632 | 0.421 | 0.158 |
| B5_calibration | spearman_conf_vs_absresid | 0.221 | 0.212 | 0.170 | 0.211 | 0.180 | 0.186 |
| B6_perturbation_rsa | rsa_spearman | 0.180 | 0.352 | 0.318 | 0.197 | 0.367 | -0.005 |
| B7_kg_reliance | model_top100_kg_share | 0.012 | 0.022 | 0.022 | 0.018 | 0.019 | 0.009 |
| B7_kg_reliance | true_top100_kg_share | 0.026 | 0.026 | 0.026 | 0.026 | 0.026 | 0.026 |
| B7_kg_reliance | reliance_ratio | 0.473 | 0.855 | 0.836 | 0.691 | 0.727 | 0.327 |

## Static benchmarks

