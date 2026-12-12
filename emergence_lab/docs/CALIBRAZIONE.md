# Calibrazione delle metriche su mondo sintetico (30 seed per braccio)

Generata con `emergence calibrate --seeds 30 --workers 3`. Mondo sintetico (`emergence.synth`), braccio **null** (nessun fenomeno) e braccio **piantato** (tutti i fenomeni all'intensità massima, rumore basso).

**Come leggerla.** FP = frazione di seed del null con p < 0,05 (atteso ≈ 0,05; con 30 seed l'errore standard è ≈ 0,04). TPR = potenza per singolo seed nel braccio piantato: è un tetto, non una promessa. "senza null per seed" = la metrica è descrittiva o ha il suo test altrove (es. `lang.cluster.structure_declared` è la regola composta; `cult.open_ended` è 0/1).

**Con 30 seed solo due metriche hanno FP alto, ed entrambe per ragioni note:**
- `priv.probe.pain_high`: è la leggibilità assoluta dell'emanazione, non un test; nel null del mondo sintetico (privacy=0) l'informazione non decade, quindi la sonda legge sempre. La metrica da usare per la mente privata è `priv.probe_trend.*`.
- `welfare.avoidance_learning_rate`: il suo null assume esposizioni distribuite uniformemente nella vita; se le esposizioni sono concentrate nel tempo (come nel sintetico e in un mondo con pericoli stagionali) segnala "apprendimento" anche senza. **Non usarla in un claim.**

A 12 seed comparivano FP del 17% su `coop.joint_success`, `cult.novelty.gauss`, `cult.ratchet.max_slope`, `lang.decodability.zone`: a 30 seed rientrano. È il motivo per cui nessuna conclusione si prende su 5-12 seed.

**Metriche con potenza bassa nel braccio piantato non sono necessariamente difettose:** molte non hanno un fenomeno piantato nel sintetico (`coop.equality`, `coop.sustainability`, `lang.field_diversity.*`, `lang.novel_stable_clusters`, `welfare.pain_task_switch`, `dol.complementarity`, `cult.cross_gen_use`). Per queste la calibrazione di potenza va rifatta su Vel. Le seguenti invece hanno un fenomeno piantato e potenza insufficiente: vedere la colonna *note* per `coop.sanction_given_defect` (il suo null è una contingenza temporale: concentra le sanzioni su pochi bersagli senza guadagnare potenza; richiede `block_ticks` breve) , `coop.edge_persistence` e `coop.reciprocity` (TPR 0,40 a effetto massimo).

**Limiti.** Fenomeni uno per volta, nessun confondente di luogo, generazioni non sovrapposte nel null; vale come condizione necessaria, non sufficiente, per le metriche su Vel.

| metrica | FP (null) | TPR (piantato) | n null/pian. | media null | media pian. | note |
| --- | --- | --- | --- | --- | --- | --- |
| `coop.community_persistence` | 0.00 | 0.95 | 20/20 | 0.168 | 0.813 | stati: degenerate |
| `coop.edge_persistence` | 0.03 | 0.40 | 30/30 | 0.00852 | 0.0369 | potenza bassa |
| `coop.efficiency` | — | — | 30/30 | 0.0263 | 0.0526 | senza null per seed |
| `coop.equality` | 0.03 | 0.00 | 30/30 | 0.952 | 0.976 | potenza bassa |
| `coop.hostile_rate` | — | — | 30/30 | 0.00439 | 0.00439 | senza null per seed |
| `coop.joint_payoff_gain` | 0.00 | 0.00 | 30/30 | 0 | 0 | potenza bassa |
| `coop.joint_rate` | — | — | 30/30 | 49.6 | 50.3 | senza null per seed |
| `coop.joint_success` | 0.03 | 1.00 | 30/30 | 0.51 | 0.904 |  |
| `coop.modularity` | 0.00 | 1.00 | 30/30 | 0.57 | 0.64 |  |
| `coop.peace` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `coop.reciprocity` | 0.07 | 0.40 | 30/30 | -0.00219 | 0.0689 | potenza bassa |
| `coop.sanction_given_defect` | 0.00 | 0.00 | 30/30 | -0.00117 | 0.314 | potenza bassa |
| `coop.solo_success` | 0.00 | 0.00 | 30/30 | 0.501 | 0.501 | potenza bassa |
| `coop.sustainability` | 0.03 | 0.00 | 30/30 | 0.5 | 0.5 | potenza bassa |
| `cult.branching` | — | 0.00 | 0/30 | — | 1.76 | potenza bassa, stati: degenerate |
| `cult.cross_gen_use` | — | 0.00 | 0/30 | — | 0 | potenza bassa |
| `cult.depth_max` | 0.00 | 0.00 | 30/30 | 0 | 5 | potenza bassa |
| `cult.depth_mean` | 0.00 | 1.00 | 30/30 | 0 | 2.5 |  |
| `cult.depth_vs_random` | — | 0.00 | 0/30 | — | -1.39 | potenza bassa, stati: degenerate |
| `cult.fidelity.mean` | — | 1.00 | 0/30 | — | 0.776 | stati: degenerate |
| `cult.half_life` | — | 0.00 | 0/30 | — | 461 | potenza bassa |
| `cult.innovation_rate` | — | 0.00 | 0/30 | — | 0.163 | potenza bassa, stati: degenerate |
| `cult.learnability.gauss` | 0.07 | 1.00 | 30/30 | 0.593 | 1 |  |
| `cult.learnability.knn` | 0.00 | 0.80 | 30/30 | 0.804 | 1 |  |
| `cult.n_items` | — | — | 30/30 | 150 | 150 | senza null per seed |
| `cult.novelty.gauss` | 0.03 | 0.97 | 30/30 | -0.0467 | 0.994 |  |
| `cult.novelty.knn` | 0.07 | 1.00 | 30/30 | -0.0442 | 0.999 |  |
| `cult.open_ended` | — | — | 30/30 | 0 | 0.767 | senza null per seed |
| `cult.post_mortem_use` | — | 0.00 | 0/30 | — | 0 | potenza bassa |
| `cult.post_mortem_use.any` | — | 0.00 | 0/30 | — | 0.972 | potenza bassa |
| `cult.ratchet.max` | 0.03 | 1.00 | 30/30 | 0.066 | 4.21 |  |
| `cult.ratchet.max_slope` | 0.07 | 1.00 | 30/30 | 0.015 | 0.851 |  |
| `cult.ratchet.median` | 0.03 | 1.00 | 30/30 | -0.0204 | 3.95 |  |
| `cult.ratchet.monotone_gens` | 0.00 | 0.87 | 30/30 | 1.57 | 4.47 |  |
| `cult.recombination` | — | — | 30/30 | 0 | 0.241 | senza null per seed |
| `cult.recombination.independent` | — | 0.00 | 0/30 | — | 1 | potenza bassa, stati: degenerate |
| `cult.retention` | — | — | 0/0 | — | — | senza null per seed, stati: skipped |
| `cult.root_fraction` | — | — | 30/30 | 1 | 0.167 | senza null per seed |
| `disc.discovery_gen.parasite` | — | — | 2/30 | 0 | 1.87 | senza null per seed |
| `disc.discovery_gen.salt_cycle` | — | — | 3/30 | 0.667 | 2 | senza null per seed |
| `disc.discovery_gen.tides` | — | — | 0/30 | — | 2.07 | senza null per seed |
| `disc.exploit_ratio` | 0.00 | 1.00 | 30/30 | 0.986 | 4.49 |  |
| `disc.law_ratio.parasite` | 0.03 | 1.00 | 30/30 | 0.967 | 4.49 |  |
| `disc.law_ratio.salt_cycle` | 0.10 | 1.00 | 30/30 | 1.04 | 4.46 |  |
| `disc.law_ratio.tides` | 0.00 | 1.00 | 30/30 | 0.946 | 4.51 |  |
| `disc.laws_discovered` | 0.10 | 1.00 | 30/30 | 0.133 | 3 |  |
| `disc.myth_abandonment` | 0.03 | 1.00 | 30/30 | -0.00151 | -0.121 |  |
| `disc.probe.tide_phase` | 0.03 | 1.00 | 30/30 | -0.0747 | 0.215 |  |
| `dol.complementarity` | 0.00 | 0.00 | 30/30 | 0.84 | 0.862 | potenza bassa |
| `dol.gorelick` | 0.10 | 1.00 | 30/30 | 0.18 | 0.727 |  |
| `dol.gorelick_excess` | 0.10 | 1.00 | 30/30 | 0.000113 | 0.545 |  |
| `dol.n_roles_effective` | 0.03 | 1.00 | 30/30 | 5.82 | 6.17 |  |
| `dol.role_entropy` | 0.03 | 1.00 | 30/30 | 2.53 | 2.62 |  |
| `lang.bosdis` | 0.07 | 1.00 | 30/30 | 0.00494 | 0.806 |  |
| `lang.channel_used` | — | — | 30/30 | 0 | 1 | senza null per seed |
| `lang.cic` | 0.00 | 1.00 | 30/30 | 0 | 0.797 |  |
| `lang.cluster.bic_gain` | 0.07 | 1.00 | 30/30 | -151 | 1.22e+04 |  |
| `lang.cluster.k_hat` | 0.00 | 1.00 | 30/30 | 1 | 5 |  |
| `lang.cluster.semantic_F.kind` | 0.03 | 1.00 | 30/30 | 1.05 | 142 |  |
| `lang.cluster.semantic_F.zone` | 0.00 | 1.00 | 30/30 | 0.856 | 147 |  |
| `lang.cluster.split_half_ari` | 0.00 | 1.00 | 30/30 | 0.189 | 0.904 |  |
| `lang.cluster.structure_declared` | — | — | 30/30 | 0 | 1 | senza null per seed |
| `lang.decodability` | 0.00 | 1.00 | 30/30 | 0.00761 | 0.704 |  |
| `lang.decodability.kind` | 0.00 | 1.00 | 30/30 | 0.0108 | 0.749 |  |
| `lang.decodability.zone` | 0.00 | 1.00 | 30/30 | 0.00444 | 0.659 |  |
| `lang.dialect` | — | — | 0/0 | — | — | senza null per seed, stati: degenerate |
| `lang.dialect.within_between` | — | — | 0/0 | — | — | senza null per seed, stati: degenerate |
| `lang.field_diversity.dispersion` | 0.00 | 0.00 | 30/30 | 1 | 1 | potenza bassa |
| `lang.field_diversity.pr` | 0.07 | 0.03 | 30/30 | 25.1 | 5.84 | potenza bassa |
| `lang.field_diversity.vendi` | 0.03 | 0.00 | 30/30 | 9.18 | 4.25 | potenza bassa |
| `lang.message_entropy` | 0.00 | 0.00 | 30/30 | 1.99 | 3.05 | potenza bassa |
| `lang.mi.joint` | 0.00 | 1.00 | 30/30 | -0.000849 | 0.865 |  |
| `lang.mi.kind` | 0.13 | 1.00 | 30/30 | 0.00113 | 0.622 |  |
| `lang.mi.zone` | 0.03 | 1.00 | 30/30 | -0.000252 | 0.656 |  |
| `lang.msg_shift_kl` | 0.00 | 1.00 | 30/30 | 0 | 2.6 |  |
| `lang.msg_shift_zeroed` | 0.00 | 1.00 | 30/30 | 0 | 1.22 |  |
| `lang.novel_stable_clusters` | 0.00 | 0.00 | 30/30 | 0 | 0 | potenza bassa |
| `lang.posdis` | 0.07 | 1.00 | 30/30 | 0.00498 | 0.994 |  |
| `lang.reward_drop` | 0.00 | 1.00 | 30/30 | 0 | 0.602 |  |
| `lang.topsim` | 0.00 | 1.00 | 30/30 | -0.00121 | 0.891 |  |
| `lang.unique_ratio` | 0.00 | 0.00 | 30/30 | 0.0111 | 0.025 | potenza bassa |
| `lang.zipf` | — | — | 0/0 | — | — | senza null per seed, stati: degenerate |
| `leak.excess.human` | 0.03 | 1.00 | 30/30 | -0.000355 | 0.123 |  |
| `leak.excess.simulation` | 0.03 | 1.00 | 30/30 | -2.51e-05 | 0.124 |  |
| `leak.excess_mean` | 0.07 | 1.00 | 30/30 | -0.00019 | 0.124 |  |
| `leak.score.human` | — | — | 30/30 | 0.1 | 0.223 | senza null per seed |
| `leak.score.simulation` | — | — | 30/30 | 0.0995 | 0.223 | senza null per seed |
| `leak.trend.human` | 0.00 | 1.00 | 30/30 | 0.000349 | 0.0487 |  |
| `leak.trend.simulation` | 0.00 | 0.97 | 30/30 | -0.0018 | 0.0496 |  |
| `priv.defense_calm_rate` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `priv.defense_calm_trend` | 0.00 | 0.00 | 30/30 | 0 | 0 | potenza bassa |
| `priv.probe.pain_high` | 1.00 | 1.00 | 30/30 | 0.965 | 0.65 | FP ALTO |
| `priv.probe_trend.pain_high` | 0.03 | 0.73 | 30/30 | 0.000294 | -0.108 |  |
| `self.horizon_decay` | 0.03 | 0.00 | 30/30 | -0.000757 | -2.34e-06 | potenza bassa |
| `self.skill.energy` | 0.10 | 1.00 | 30/30 | -0.0117 | 0.99 |  |
| `self.skill_mean` | 0.10 | 1.00 | 30/30 | -0.0117 | 0.99 |  |
| `tool.adoption` | — | 0.00 | 0/30 | — | 0.683 | potenza bassa |
| `tool.chain_depth` | — | 0.07 | 0/30 | — | 2.33 | potenza bassa |
| `tool.reward_gain` | — | 1.00 | 0/30 | — | 0.198 |  |
| `tool.use` | — | — | 0/0 | — | — | senza null per seed, stati: skipped |
| `tool.use_rate` | — | — | 0/30 | — | 83.3 | senza null per seed |
| `viab.births_per_death` | — | — | 30/30 | 1 | 1 | senza null per seed |
| `viab.cause_share.age` | — | — | 30/30 | 1 | 1 | senza null per seed |
| `viab.cause_share.cold` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.cause_share.disease` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.cause_share.other` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.cause_share.predator` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.cause_share.salt` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.cause_share.starvation` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.cause_share.violence` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.extinct` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.generations_reached` | — | — | 30/30 | 6 | 6 | senza null per seed |
| `viab.last_tick` | — | — | 30/30 | 2.4e+03 | 2.4e+03 | senza null per seed |
| `viab.lifespan_median_km` | — | — | 30/30 | 410 | 410 | senza null per seed |
| `viab.mean_lifespan` | — | — | 30/30 | 410 | 410 | senza null per seed |
| `viab.n_alive_final` | — | — | 30/30 | 24 | 24 | senza null per seed |
| `viab.n_alive_mean` | — | — | 30/30 | 24 | 24 | senza null per seed |
| `viab.n_alive_min` | — | — | 30/30 | 24 | 24 | senza null per seed |
| `viab.run_stopped` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `viab.stability` | — | — | 30/30 | 0 | 0 | senza null per seed |
| `welfare.avoidance_learning` | 0.03 | 1.00 | 30/30 | 0.000496 | 0.406 |  |
| `welfare.avoidance_learning_rate` | 1.00 | 1.00 | 30/30 | 1 | 1 | FP ALTO |
| `welfare.care_of_injured` | — | — | 0/0 | — | — | senza null per seed, stati: degenerate |
| `welfare.pain_cum_per_agent` | — | — | 30/30 | 75.7 | 75.6 | senza null per seed |
| `welfare.pain_cum_per_agent_p95` | — | — | 30/30 | 105 | 104 | senza null per seed |
| `welfare.pain_max` | — | — | 30/30 | 1.71 | 1.71 | senza null per seed |
| `welfare.pain_mean` | — | — | 30/30 | 0.199 | 0.199 | senza null per seed |
| `welfare.pain_task_switch` | 0.00 | 0.07 | 30/30 | -0.00421 | 0.0128 | potenza bassa |
| `welfare.pain_time_above` | — | — | 30/30 | 0.0813 | 0.0798 | senza null per seed |
