# sgym: risultati misurati

Tutto misurato in questo container (4 vCPU Xeon 2,1 GHz, 16 GB, kernel 6.18,
niente /dev/kvm), 13 dicembre 2026. Un solo seed per esperimento: le differenze
di pochi punti tra varianti non sono significative finché non si ripetono con
più seed. File grezzi in `results/`.

## 1. Palestra reale (namespace + eBPF)

| Run | Episodi ok | Paralleli | Episodi/ora | Eventi/s | CPU-s/episodio | Eventi persi |
|---|---|---|---|---|---|---|
| real1 | 24/24 | 8 | 528 | 2.166 | 3,01 | 0 / 354.562 |
| real2 | 192/192 | 32 | 1.844 | 8.968 | 3,19 | 0 / 3.361.385 |
| real3 | 256/256 | 48 | 2.248 | 13.540 | 5,89 (CPU condivisa con JAX) | 0 / 5.550.431 |

Test kernel (`tests/test_real_kernel.py`, root, eBPF vero): 3/3.
Catena ssh con exfil verificata a contenuto, episodio benigno con zero eventi
evil, webshell: le shell iniettate sono evil, il server vulnerabile no.

## 2. Librerie distillate

| Libreria | Fonte | Chunk (benigni / evil) | Istanze di primitive |
|---|---|---|---|
| lib_train | real2 | 91.934 (82.741 / 9.193) | 589 |
| lib_eval | real1 | 9.584 | 71 |
| lib_ood_train | real2+real3 senza lateral, fileless, cryptominer, explore | 139.564 | 849 (21 primitive mai viste) |
| lib_ood_eval | famiglie escluse + benigno di real1 | 41.442 (86 episodi) | 316 |

Valutazione **per processo** (score del processo = max sui suoi chunk), come
indicato dallo Stage A su BETH: gli attacchi sono fatti di processi
singolarmente normali.

## 3. League red vs blue

Detector: EventTransformer di stpu, piccolo (d_model 64, 2 layer), loss NLL
next-event, score = NLL, soglia tau calibrata all'1% di FP sui benigni della
libreria di training. Red: PPO + Prioritized Level Replay su (obiettivo, canale),
256 ambienti x 16 step, 10 iterazioni per round. Blue: 300 step di
outlier-exposure per round (LM sui benigni + spinta oltre tau sulle finestre
che il red ha usato).

### 3a. In distribuzione (stesse famiglie, host diversi)

| Round | Red: vince / rilevato | AUROC | TPR@1% FP | TPR@0,1% FP |
|---|---|---|---|---|
| 0 (solo pretrain) | | 0,751 | 13,0% | 0,4% |
| 1 | 75,5% / 0,9% | 0,978 | 77,0% | 18,8% |
| 2, reward originale | 0% / 0,07% | **0,946** | **52,9%** | 15,5% |
| 2, reward a missione | 21,4% / 77,5% | 0,988 | 88,0% | 36,4% |
| 3, reward a missione | 22,7% / 76,9% | 0,990 | 95,0% | 55,2% |

**Difetto trovato e corretto.** Con reward {obiettivo +10, rilevato -10,
stop 0}, quando il detector prende ogni percorso la policy razionale del red è
non attaccare: al round 2 ha prodotto 26 chunk invece di ~2.500, e il blue,
senza dati avversari, è peggiorato (TPR@1% da 77% a 53%). Fix
(`SimConfig.penalty_abstain`, `stealth_coef`; flag `--mission`): finire senza
obiettivo costa più che essere preso, e un termine denso premia gli attacchi
più vicini alla soglia. Test: `test_mission_reward_prevents_abstention...`
(con detector perfetto: tentativi per episodio 0,97 → 0,0 senza missione,
0,97 → 0,97 con missione).

### 3b. Fuori distribuzione (famiglie d'attacco mai viste in training)

Stesso detector pre-addestrato (1.500 step) come partenza per tutte le varianti.

| Variante | Round | AUROC | TPR@1% FP | TPR@0,1% FP |
|---|---|---|---|---|
| partenza | 0 | 0,783 | 16,5% | 0,7% |
| red a missione | 1 | 0,991 | 72,9% | 37,7% |
| red a missione | 2 | 0,996 | 94,1% | 55,8% |
| senza red (1.000 chunk evil casuali dalla libreria per round) | 1 | 0,994 | 87,4% | 45,6% |
| senza red | 2 | 0,996 | 90,7% | 51,4% |
| solo LM, stesso budget, niente attacchi | 1 | 0,810 | 25,9% | 2,7% |
| solo LM | 2 | 0,823 | 27,1% | 2,8% |

Lettura onesta:
* Il guadagno grande (17% → 90%+) viene **dai dati d'attacco etichettati**, non
  dal training in più (solo LM: 27%).
* Red agent contro "attacchi noti a caso": al round 1 vince il controllo, al
  round 2 il red è avanti di 3-4 punti. Con un seed solo è un pareggio. Il red
  nel simulatore può solo ricombinare esecuzioni reali, quindi non può
  insegnare al blue niente che la libreria non contenga già: il suo valore
  atteso è nella scelta di *quali* combinazioni sono difficili, non in
  comportamenti nuovi. Serve: più seed, e red che aggiunge episodi reali
  nuovi (vedi drift).
* "Fuori distribuzione" qui significa famiglie di attacco tenute fuori, non
  host o carichi benigni diversi. I benigni vengono dallo stesso generatore:
  l'1% di FP su traffico di produzione vero sarà peggiore. Non usare questi
  numeri come stima di produzione.

## 4. Simulatore vs reale (drift)

16 catene prodotte dal red (detector del round 3) rieseguite nella palestra
reale (16/16 ok), confrontate con 256 esecuzioni simulate della stessa catena.

| Metrica | Libreria v1 | Libreria v2 (attribuzione per albero) |
|---|---|---|
| Rilevamento: sim / reale | 76% / 56% | 64% / 56% |
| Errore medio sul rilevamento per catena | 0,38 | **0,07** |
| Successo non rilevato: sim / reale | 21% / 38% | 31% / 38% |
| Errore medio sul successo per catena | 0,33 | **0,06** |
| Score max per episodio, mediana sim / reale | 26,7 / 15,6 | 17,1 / 15,6 |
| KS tra le distribuzioni di score | 0,77 | 0,20 |
| Quantile medio del reale nella distribuzione sim (calibrato = 0,5) | 0,18 | **0,50** |
| Divergenza JS dei token, campo peggiore | 0,18 (comm) | 0,09 (comm) |

**Causa dello scarto v1.** La libreria attribuiva ogni processo nuovo al passo
durante cui era nato. I processi di sfondo (ciclo di riavvio del miner,
beacon) continuano a generare figli nei passi successivi, quindi un passo
silenzioso come `persist.bashrc` si portava dietro in media 8,5 chunk del
miner. Ora un processo appartiene al passo che ha avviato il suo albero di
processi evil, fermandosi alla shell interattiva dell'attaccante
(`persist.bashrc`: 8,45 → 1,1 chunk per istanza; `impact.miner`: 8,5 → 17,5).
Il red della league è stato addestrato sulla v1: credeva rumorosi passi che
non lo sono. Le metriche di valutazione del detector (sezione 3) non cambiano,
perché usano i chunk reali dei processi, non le istanze del simulatore.

Altri due difetti di misura corretti in `drift.py`: lo score era confrontato
per step nel sim contro per finestra nel reale (ora massimo per episodio su
entrambi i lati), e i token del reale erano confrontati con tutta la libreria
invece che con ciò che il sim aveva emesso per quelle catene.

Limite visibile: 16 catene, 7 distinte, 9 su 16 sono `persist.bashrc`. La
policy del red è collassata su poche catene corte: PLR concentra il 65% della
probabilità su un livello. Prima di fidarsi del red serve più entropia o un
bonus di novità sulle catene.

## 4b. League v2: libreria corretta, red diversificato, 3 seed (14 dicembre)

Cambiamenti rispetto alla sezione 3: libreria fuori distribuzione ricostruita con l'attribuzione
per albero di processi; curriculum PLR con temperatura 1,0 (con 0,3 il 65% degli episodi andava su un
solo livello, persistenza via ssh); bonus di novità sulle coppie (livello, primitiva), coef 0,3, conteggi
relativi con decadimento 0,5 (`PPOConfig.nov_coef`). Stesso detector pre-addestrato di partenza per
tutte le run (solo benigni: le correzioni della libreria non lo toccano), seed 0-2 per red e blue.
File: `results/v2_*`.

Diversità del red (catene eseguite distinte / episodi, round 1): 419/1.259, 460/1.274, 452/1.199;
23 primitive usate; livello più frequente al 24%. Prima: 9 catene su 16 esportate erano la stessa.

| Variante | Round | AUROC | TPR@1% FP | TPR@0,1% FP |
|---|---|---|---|---|
| red (missione + novità) | 1 | 0,9919 ± 0,0004 | 82,0% ± 3,8 | 42,8% ± 1,4 |
| senza red | 1 | 0,9936 ± 0,0004 | 86,4% ± 0,8 | 45,4% ± 5,6 |
| red (missione + novità) | 2 | 0,9956 ± 0,0005 | **91,4% ± 0,3** | 52,7% ± 7,9 |
| senza red | 2 | 0,9951 ± 0,0007 | 87,6% ± 4,0 | **61,6% ± 8,9** |

(media ± deviazione standard su 3 seed; senza red seed 0 = run della sezione 3b, che non dipende
dalla libreria del simulatore.)

Verdetto: **il red agent non batte il controllo.** Al round 2 è più stabile e un po' più alto all'1% di
FP (+3,8 punti, t di Welch ≈ 1,6), più basso allo 0,1% (-8,9 punti, t ≈ -1,3): nessuna delle due
differenze è significativa con 3 seed. Coerente con il limite di fondo: il simulatore ricombina
esecuzioni reali, quindi il red sceglie combinazioni ma non inventa comportamenti. Il suo valore
va cercato fuori dal simulatore (catene che il red trova e che vengono rieseguite nel reale ed entrano
nella libreria), non in più round di simulazione.

Al round 2 il red non vince più niente nel simulatore (rilevato 99,8%): il detector chiude tutte le
combinazioni della libreria. Anche questo dice che il collo di bottiglia è la libreria, non l'RL.

## 4c. Palestra reale v2 (run real4)

Aggiunti in `world.py`/`scenarios.py`/`operator.py` (sono i falsi positivi dominanti misurati su BETH):
* sshd con UsePAM (75% degli host): pam_motd esegue update-motd.d (sysinfo, aggiornamenti) a ogni
  sessione ssh, anche quella dell'attaccante; password auth sul 30% di questi;
* apt periodico da cron (apt-get update contro il mirror + upgrade simulato), periodo 7-17 minuti;
* rumore SSH da internet (65% degli episodi): scanner di versione e tentativi di password con nomi
  comuni e a volte un utente vero. Tutto etichettato benigno.

real4: 256/256 ok, 6.591.155 eventi, 0 persi; 199 host con PAM+motd, 207 con apt, 174 con rumore
SSH (4.219 tentativi). 11,1 CPU-s per episodio, misurati con la league JAX in parallelo sulle stesse
4 vCPU: non confrontabile con i 3,2 della sezione 1.

Due bug di verifica trovati e corretti:
* exfil via DNS mai verificato: `xxd` non è installato e il ciclo usciva con 0 senza inviare nulla
  (4 passi "ok" in real2/3); inoltre ogni datagramma era una cattura separata e il decoder non li
  riassemblava. Ora `od`, catture UDP per sorgente, e un passo con "command not found" è un fallimento;
* exfil di chiavi SSH mai verificato (0 su 1.527): l'ago univa due righe del PEM senza il ritorno a
  capo. Ora due aghi, una riga ciascuno. `sgym.real.reverify` ha rifatto la verifica su tutti gli
  episodi dalle catture salvate: 17 chiavi verificate, 7 episodi con exfil che prima non risultava.
Test kernel: 4/4 (nuovo: sfondo server + exfil DNS verificato).

Export per la ricerca sul detector: `sgym.real.export` → Parquet per episodio con le colonne stpu
+ campaign/run, `manifest.csv`, `processes.parquet`. In `sentinel/sgym_traces/` (744 episodi, 16 M
eventi) e `sentinel/sgym_traces_batch2.zip` (solo real4).

## 4d. Drift con il red diversificato (libreria v3 = v2 + exfil ri-verificati)

32 catene per prova, rieseguite nella palestra reale (32/32 ok). File: `results/drift2`, `results/drift3`.

| Detector | Catene distinte | Rilevamento sim / reale | Errore per catena | Successo non rilevato sim / reale | Errore | Quantile del reale nel sim | KS score |
|---|---|---|---|---|---|---|---|
| iniziale (red vince circa metà) | 27 / 32, 17 primitive | 30,5% / 28,1% | 0,07 | 53,9% / 59,4% | 0,11 | 0,52 | 0,19 |
| dopo il round 1 | 18 / 32, 11 primitive | 100% / 100% | 0,00 | 0% / 0% | 0,00 | 0,68 | 0,48 |

La prova che conta è la prima: con un detector che non prende tutto, il simulatore prevede
rilevamento e successo delle catene del red entro 7-11 punti per catena, e lo score reale cade al
centro della distribuzione simulata. La seconda concorda solo perché il detector prende tutto. Lì il
reale ha score un po' più alti del sim (quantile 0,68), quindi il sim è leggermente ottimista per il
red. Resta alta la divergenza sul campo `comm` (JS 0,34 nella prima prova): i nomi dei processi
delle catene replicate differiscono da quelli delle istanze di libreria campionate. È da indagare
prima di fidarsi del sim su detector che pesano molto `comm`.

## 5. Costi

Simulatore su CPU: 220-440 step/s (collo di bottiglia: il forward del
detector). Un round della league (10 iterazioni red da 4.096 step + 300 step
blue + valutazione) costa 15-25 minuti su 4 vCPU. Il pre-training di 1.500
step sulla libreria OOD: ~30 minuti. Due job JAX insieme su 16 GB: uno è stato
ucciso per memoria; un job per volta.

## 6. Prossimi passi, in ordine

1. Fatto (sezione 4b): il red non batte il controllo. Prossimo passo utile: far entrare nella
   libreria come episodi reali nuove le catene del red e quelle con drift alto, e misurare se *quello*
   migliora il detector sulle famiglie tenute fuori.
2. Più diversità reale, non più episodi: nuove primitive (in particolare quelle che non lasciano
   processi nuovi), host con systemd, installazioni vere di pacchetti, logrotate.
4. Rootfs dedicata (debootstrap) come lowerdir al posto della root dell'host.
5. Tier Firecracker per gli attacchi al kernel, su hardware con KVM.
