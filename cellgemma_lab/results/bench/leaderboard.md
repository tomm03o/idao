# CellGemma benchmark leaderboard

K562 CRISPRi, 197 perturbations.

| benchmark | metric | cellgemma_dense_readout | control_shuffled_perturbation |
|---|---|---|---|
| B1_specific_response | spearman_all | 0.125 | -0.025 |
| B1_specific_response | spearman_top200 | 0.234 | -0.030 |
| B2_direction_top50 | up_correct | 0.640 | 0.432 |
| B2_direction_top50 | down_correct | 0.666 | 0.475 |
| B2_direction_top50 | base_rate_up | 0.485 | 0.485 |
| B2_direction_top50 | balanced | 0.653 | 0.454 |
| B3_effect_enrichment | effect_ratio | 2.736 | -0.262 |
| B4_self_knockdown | n_tested | 183 | 183 |
| B4_self_knockdown | median_rank_pct | 0.008 | 0.293 |
| B4_self_knockdown | frac_top1pct | 0.536 | 0.016 |
| B5_calibration | spearman_conf_vs_absresid | 0.226 | 0.176 |
| B6_perturbation_rsa | rsa_spearman | 0.384 | -0.009 |
| B7_kg_reliance | model_top100_kg_share | 0.014 | 0.009 |
| B7_kg_reliance | true_top100_kg_share | 0.025 | 0.025 |
| B7_kg_reliance | reliance_ratio | 0.563 | 0.348 |

## Static benchmarks

- **B8_decoder_sign**: {"mean": 0.681, "worst": "k562"}
- **B9_embedding_knowledge**: {"kg_knn_enrichment": 29.811, "kg_auroc": 0.665, "generic_response_probe_r2_mean": 0.542}
- **B10_context_interaction**: not available (inputs missing)
- **B11_pipeline_generation**: not available (inputs missing)
