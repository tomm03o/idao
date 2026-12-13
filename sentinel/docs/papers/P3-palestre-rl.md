# P3. Palestre RL (sgym): host reali, simulatore distillato, league red vs blue

Fonte: `../../sgym-rl-gyms.zip` (`sgym/README.md`, `sgym/docs/RESULTS.md`) e `../../sgym_traces/`. Tutto misurato in container (4 vCPU Xeon 2,1 GHz, 16 GB, kernel 6.18, no /dev/kvm). **Un seed per esperimento**: differenze di pochi punti non significative.

## Architettura

1. **Palestra reale** (`sgym/real`): host Linux veri in sandbox a namespace, servizi/utenti/segreti generati, app web vulnerabile, cron, attaccante via canali veri (chiave SSH rubata, command injection, reverse shell). Tracer eBPF full-syscall → `sentinel.event.v1`, etichette per processo (cgroup + provenienza) senza lasciare tracce nel flusso.
2. **Simulatore JAX** (`sgym/sim`) distillato dalle tracce reali: non inventa syscall. Red = PPO + Prioritized Level Replay.
3. **Ciclo di onestà** (`sgym/distill/drift.py`): le catene del red rieseguite nel reale e confrontate.

## Dati prodotti

744 episodi, 16,07 M eventi, 384.227 processi: 577 attacchi (10 famiglie: db_dump, cryptominer, lateral, ransomware, insider, fileless, cred_exfil, backdoor, explore, replay) + 167 benigni. real1-3 + drift1 (488 ep.) senza background di server; real4 (256 ep.) con pam_motd, apt periodico, rumore SSH da internet.

## Throughput

| Run | Ep. ok | Paralleli | Ep./ora | Eventi/s | CPU-s/ep. | Persi |
|---|---|---|---|---|---|---|
| real1 | 24/24 | 8 | 528 | 2.166 | 3,01 | 0 |
| real2 | 192/192 | 32 | 1.844 | 8.968 | 3,19 | 0 |
| real3 | 256/256 | 48 | 2.248 | 13.540 | 5,89 | 0 |

100.000 episodi ≈ 89 CPU-ore (~3 h su 32 vCPU). Tier Firecracker non misurato (serve KVM).

## League (OOD = famiglie di attacco mai viste)

| Variante | AUROC | TPR@1% FP |
|---|---|---|
| Partenza (pretrain) | 0,783 | 16,5% |
| Red a missione, round 2 | 0,996 | 94,1% |
| Senza red (attacchi noti casuali) | 0,996 | 90,7% |
| Solo LM, niente attacchi | 0,823 | 27,1% |

Lettura: il guadagno viene dai **dati d'attacco etichettati**; il valore del red non è provato (pareggio con un seed). Difetto corretto: con reward originale il red si astiene e il blue peggiora (TPR 77%→53%); fix `--mission` (penalty_abstain, stealth_coef).

## Drift sim→reale

| Metrica | Lib v1 | Lib v2 (attribuzione per albero) |
|---|---|---|
| Errore medio rilevamento | 0,38 | 0,07 |
| Errore medio successo | 0,33 | 0,06 |
| KS score | 0,77 | 0,20 |
| Quantile medio reale in sim | 0,18 | 0,50 |

Limite: 16 catene, 7 distinte, 9 `persist.bashrc`; il red collassa su poche catene (PLR 65% su un livello).

## Limiti

46 primitive scritte da noi = una grammatica, non 577 campagne reali (per transfer: tenere fuori intere famiglie). Benigno generato (manca systemd, unattended-upgrades, package install, logrotate); cron compresso; rootfs = overlay del container; FPR ottimistico.

## Prossimi passi

League su lib v2 con 3 seed; bonus di novità; catene con drift alto rientrano come episodi reali; rootfs debootstrap; tier Firecracker su hardware con KVM.
