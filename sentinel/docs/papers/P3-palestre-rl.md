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

---

## Aggiornamento 14 dicembre 2026 (league v2, real4, drift v2)

Fonte: `code/sgym/docs/RESULTS.md` sezioni 4b-4d, zip `archives/sgym-rl-gyms-v2.zip`.

**League v2** (libreria corretta con attribuzione per albero, PLR temperatura 1,0, bonus di novità, 3 seed). Diversità del red: 419-460 catene distinte per round (prima 9/16 identiche).

| Variante | Round | AUROC | TPR@1% FP | TPR@0,1% FP |
|---|---|---|---|---|
| red (missione + novità) | 2 | 0,9956 ± 0,0005 | 91,4% ± 0,3 | 52,7% ± 7,9 |
| senza red | 2 | 0,9951 ± 0,0007 | 87,6% ± 4,0 | 61,6% ± 8,9 |

**Verdetto: il red agent non batte il controllo senza red** (nessuna differenza significativa con 3 seed). Il simulatore ricombina esecuzioni reali; al round 2 il detector chiude tutte le combinazioni. Il collo di bottiglia è la libreria reale, non l'RL.

**real4**: 256 episodi con falsi positivi realistici (sshd PAM+motd su 199 host, apt periodico su 207, rumore SSH internet su 174, 4.219 tentativi): 6,59 M eventi, 0 persi, 11,1 CPU-s/episodio (con league in parallelo, non confrontabile con 3,2).

**Due bug di verifica exfil corretti**: DNS (mancava `xxd`, datagrammi non riassemblati) e chiavi SSH (ago di due righe PEM). Dopo `sgym.real.reverify`: 17 chiavi verificate, 7 episodi con exfil prima non riconosciuta. Test kernel 4/4, unit 13/13.

**Drift v2** (32 catene rieseguite nel reale, 32/32 ok): con detector che non prende tutto, rilevamento sim 30,5% vs reale 28,1%, errore per catena 0,07, quantile del reale nel sim 0,52. Resta alta la divergenza JS sul campo `comm` (0,34): da indagare prima di fidarsi del sim su detector che pesano `comm`.

**Raccomandazione del thread**: niente altri round RL; servono nuove catene eseguite davvero che entrino nella libreria, più diversità reale (primitive senza nuovi processi, systemd, installazioni di pacchetti, logrotate).
