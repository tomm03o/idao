# P1. Rilevamento di attacchi per processo e per sessione: diagnosi e strato statistico

Fonte: artifact https://claude.ai/artifact/N6x39PrWcNrRBNy6jgBEpW (13 dic 2026). Codice: `vel-specie/sentinel_tpu/research/` sul PC dell'utente (`audit_labels.py`, `score_events.py`, `detect.py`, `per_host.py`, `baseline_iforest.py`, `prepare_canonical.py`; test in `tests/test_research.py`, 5/5).

## Sommario

Lo Stage A (modello micro, 2,7 M parametri nel tronco) impara bene la normalità (perplexity di validazione BETH 1,022 vs 1,79 del trigramma; THEIA 1,317 vs 1,80), ma il punteggio "massimo sorpresa per processo" si ferma a AUROC ~0,77 su BETH indipendentemente dalla taglia (0,767 vs ~0,76). Il limite non è la capacità del modello: è come il punteggio viene aggregato e calibrato, più la natura delle etichette. Un nuovo strato statistico sopra le stesse probabilità porta THEIA a AUROC 0,937 (88,0% TPR all'1% FPR, FPR reale 0,93%) con l'aggiunta di novità d'identità; su BETH per processo il guadagno è piccolo.

## 1. Diagnosi del fallimento su BETH

1. **Etichette di provenienza, non di comportamento.** 48 dei 150 processi evil (32%) hanno la stessa sequenza di eventi di un processo benigno (login dell'attaccante: motd, landscape, `systemd --user`). Solo la sessione li distingue.
2. **Raro non è malevolo.** I falsi positivi in cima sono manutenzione rara (`apt-key`, `apt-get`, `unattended-upgrades`, motd) e brute force SSH da internet (sus, non evil).
3. **Statistica sbagliata.** Il massimo su n eventi cresce con n e mescola incertezza aleatoria (campi ad alta entropia come dt, path) con novità vera.
4. **Host non intercambiabili.** Soglia all'1% fissata su host di calibrazione: FPR reale 21-35% sugli host di test.
5. BETH ha solo **3 campagne d'attacco indipendenti** (host 217, 105, 4); l'host 217 è dominato da un flood di `connect`. Isolation Forest del paper riprodotto: 0,857 per evento (pubblicato 0,850), ma 0,598 per processo (TPR 4,7%).

## 2. Metodo

Per ogni evento t e campo f la rete dà sorpresa osservata, attesa (entropia H) e varianza (varentropia V). Teste fattorizzate per campo:

```
S_t = sum_f w_f (-log p(x_{t,f} | x_{<t})),  mu_t = sum_f w_f H_{t,f},  sigma_t^2 = sum_f w_f^2 V_{t,f}
```

- **p-value conformal Mondrian** per tipo di evento sull'eccesso S_t - mu_t, su host benigni mai visti (cross-fit per host): p_t = (1 + #{j: s_j >= s_t}) / (|C_e| + 1).
- **e-process** con calibratore misto di Vovk-Wang, e(p) = (1 - p + p ln p) / (p (ln p)^2), e **CUSUM di Page** per raffiche di evidenza.
- **Minimo p con Bonferroni** (n_p * min p) per correggere il bias di lunghezza.
- **Rarità nella flotta**: numero di altri host con lo stesso insieme di coppie evento@comando (transduttivo, senza etichette).
- **ACAT** (Cauchy, Liu e Xie 2020): T = (1/K) sum tan((0.5 - p_k) pi). Valida per qualsiasi dipendenza. Definita dopo aver visto le singole statistiche su entrambi i dataset: non è una scelta cieca.
- **Sessioni**: componenti dell'albero dei processi tagliando gli archi da un server (>= 8 figli e vita >= metà traccia). Nessun nome di programma scritto a mano.
- **Garanzia FA**: soglia = quantile conformal (1-alpha) su benigni di calibrazione; con scambiabilità P(FA) <= alpha. Se salta, quantile tracking online (Angelopoulos, Candès, Tibshirani 2023): controllo medio con errore O(1/T).

## 3. Risultati

Per processo, stesso checkpoint (intervalli bootstrap sui processi, ottimistici):

| Metodo | BETH AUROC | BETH TPR@1% | THEIA AUROC | THEIA TPR@1% | THEIA FPR reale |
|---|---|---|---|---|---|
| Max sorpresa | 0,730 | 2,7% | 0,603 | 13,6% | 0,51% |
| Media sorpresa | 0,745 | 0,7% | 0,685 | 12,8% | 1,02% |
| e-process CUSUM | 0,782 | 2,0% | 0,683 | 8,0% | 1,07% |
| CUSUM per campo | 0,708 | 2,7% | 0,749 | 5,6% | 0,84% |
| Minimo p Mondrian + Bonf. | 0,748 | 0,0% | 0,878 | 47,2% | 0,85% |
| e-process + rarità flotta | 0,817 | 2,0% | n/d | n/d | n/d |
| **ACAT** | 0,759 | 0,7% | 0,872 | 48,0% | 1,04% |
| Isolation Forest (paper) | 0,598 | 4,7% | n.c. | n.c. | n.c. |

Nessuna statistica vince ovunque; ACAT non è mai peggiore del metodo attuale.

**Novità d'identità ("first seen")** (comando mai visto, coppia padre-figlio mai vista, comando con classe di uid mai vista):

| Metodo | BETH AUROC | BETH sessioni @1% | THEIA AUROC | THEIA TPR@1% | THEIA FPR reale |
|---|---|---|---|---|---|
| Solo novità | 0,695 | 7/10 | 0,885 | 77,6% | 0,51% |
| ACAT + novità | 0,756 | 7/10 | **0,937** | **88,0%** | 0,93% |

Per sessione BETH: AUROC 0,941 (max sorpresa) → 0,955 (ACAT); 5-6 sessioni su 10 all'1% FPR, 7/10 con novità.

**Calibrazione per host** (BETH, burn-in prima metà, test seconda metà, alpha 1%; host 217 escluso): la rete prende più attacchi dell'Isolation Forest ma con 5-30× i suoi falsi allarmi (es. host 4: 12,4 FA/h vs ~1). Le feature grezze dell'IF sono stazionarie; la sorpresa della rete no, perché il benigno cambia fra prima e seconda metà.

## 4. Limiti e onestà

- Nessun "superamento dello stato dell'arte" dimostrabile: i lavori pubblicati misurano altre unità (evento / finestra di grafo). Kairos su THEIA: AUROC 0,995-0,998 su finestre di grafo con etichette DARPA originali; il nostro 0,872-0,937 è per processo con etichette REAPr e split temporale.
- Poche campagne indipendenti (3 BETH, poche THEIA); THEIA è un solo host, split temporale; campionato per la RAM (6 M eventi train, 2 M val, tutti i 125 processi d'attacco, 25% dei benigni di test).
- ~14 statistiche provate sugli stessi dati di test: il migliore per dataset è ottimistico.
- THEIA senza ppid/uid: la novità è quasi solo "eseguibile mai visto"; gli impianti (`profile (deleted)`, `gtcache`, `clean`) sono binari nuovi, il caso facile. Un attaccante living-off-the-land (sh, bash) lo aggira; su BETH per processo non aiuta, per sessione sì (5→7/10).
- Modello small su Kaggle non valutato (kernel in coda).

## 5. Prossimi passi

1. Calibrare sempre per host, online. 2. Allarmare per sessione. 3. Dare alla rete i segnali d'identità (uid, eseguibile, coppia padre-figlio) come campi con peso proprio. 4. Testa supervisionata leggera su pochi incidenti. 5. Più campagne indipendenti (DARPA TC E5, QUT-DV25, tracce sgym): ~100 per famiglia per TPR ±0,08.

---

## Aggiornamento 14 dicembre: trasferimento dalla palestra

Codice: `code/sentinel_tpu_research/research/` (`gym_canon.py`, `gym_canon_merge.py`, `transfer_head.py`). Una testa a pesi non negativi su -log p conformal, addestrata sugli episodi sgym (palestra locale + real4) e valutata su THEIA, dà **AUROC 0,856, TPR 40,8% all'1% FPR, FPR reale 0,56%**. Non ha visto THEIA in training (addestrata su THEIA stessa avrebbe troppi pochi attacchi veri). È inferiore all'AUROC 0,937 di ACAT + novità, che però usa componenti scelti guardando gli stessi dati.

Con il background da server realistico (sshd PAM+motd, apt, rumore SSH) la palestra riproduce il problema di BETH: sugli host con quel background il FPR reale sale al **5,2%** con soglia all'1%. Il trasferimento a THEIA non cambia. Conclusione: la calibrazione per host (quantile tracking online) non è opzionale.
