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

## 5. Costi

Simulatore su CPU: 220-440 step/s (collo di bottiglia: il forward del
detector). Un round della league (10 iterazioni red da 4.096 step + 300 step
blue + valutazione) costa 15-25 minuti su 4 vCPU. Il pre-training di 1.500
step sulla libreria OOD: ~30 minuti. Due job JAX insieme su 16 GB: uno è stato
ucciso per memoria; un job per volta.

## 6. Prossimi passi, in ordine

1. Rifare la league con la libreria v2 (red addestrato sul simulatore calibrato)
   e 3 seed per variante, per decidere se il red batte davvero il controllo.
2. Bonus di novità sulle catene del red e drift con 64+ catene distinte.
3. Le catene con drift alto rientrano nella libreria come episodi reali nuovi:
   è l'unico modo in cui il simulatore impara comportamenti nuovi.
4. Rootfs dedicata (debootstrap) come lowerdir al posto della root dell'host.
5. Tier Firecracker per gli attacchi al kernel, su hardware con KVM.
