# Pipeline Sentinel Stage A v3 (v-next)

Codice: `sentinel/code/stpu_v3/` (23 test, `python -m pytest tests`). Base: la bozza v3-MoE di Gemini
(`sentinel-stage-a-lab/stpu_v2_fork`, mai addestrata: nessun output né checkpoint v3 sul PC), corretta e
completata. Data: 14 dicembre 2026. Dove un numero non è stato rimisurato lo dico.

## 1. Difetti trovati nella bozza v3 (verificati sul codice)

| # | Difetto | Prova | Correzione |
|---|---|---|---|
| 1 | Dispatch MoE non causale: gli esperti scelgono i top-C token dell'intera sequenza, quindi lo scarto del token *t* dipende dai punteggi dei token successivi | Cambiando solo i token dopo *t0*, i logit prima di *t0* cambiano di 2-3e-3 (config piccola, CF 0,5). Nel nuovo modello: < 1e-5 | priorità per posizione; test `test_logits_at_t_do_not_depend_on_future` |
| 2 | LUT `net -> (famiglia, porta)` fuori di uno: `port_class` = 1 + porta, la LUT usava il valore come porta | SSH/NTP/HTTPS finivano nel bucket sbagliato o in uno grossolano | LUT rifatta sulla semantica reale + test |
| 3 | NLL dei campi opzionali distorta: loss 0,65 CE(presenti) + 0,35 CE(tutti) | il valore NONE è sottopesato di ~0,35: la NLL che lo scorer legge come verosimiglianza è falsata | verosimiglianza propria: -log p(presente) - [presente] log p(valore \| presente); stessa funzione per loss, NLL, H e V |
| 4 | Label smoothing sull'evento | falsa le probabilità che lo scorer usa | rimosso |
| 5 | LR coseno legato al tempo di parete | non riproducibile fra T4 e TPU | passi fissi dopo una misura di throughput, tetto di epoche |
| 6 | Scorer: calibrazione globale, nessun tipo di evento, nessun host, z-score calcolato sul test, pesi 0,45/0,35/0,20 scelti a mano | contraddice lo schema migliore già trovato (P1) | `scoring.py`: Mondrian per tipo e host, sessione, novità, ACAT |
| 7 | Dati: DongTing nel mix (nessun tempo/argomento/comm, etichetta = bug del kernel), THEIA scaricato a runtime, nessuna traccia sgym, selezione del checkpoint 0,6/0,4 su due sole sorgenti | README e codice | DongTing fuori (motivato in `prepare_data.py`), corpus preparato una volta, media uguale per sorgente |
| 8 | Documentazione incoerente (57 M nel README, 68,5 M nel codice) | | conteggio analitico confrontato con `init` in test |

Non verificato da me: le cifre del README di Gemini sulla v2 sono in `v2_comparison.json` e il confronto a parità
di scorer dà +4,7 punti (v2 `eproc_dual` 0,853 contro v1 `eproc_dual` 0,806), non +8,6.

## 2. Architettura dei dati

| Sorgente | Train (benigno) | Cal | Test | Nota |
|---|---|---|---|---|
| BETH | 2,2 M eventi, 10 host | 3 host | 4 host, 148 processi evil | 3 campagne indipendenti (host 217, 105, 4) |
| sgym gym2 (+ batch2/real4) | 3,3 M eventi, 203 episodi | 60 episodi | 761 episodi, 710 attacchi | una sola grammatica di 46 primitive |
| THEIA E3 | 1,5 M (campione di processi interi) | 0,5 M | 2,5 M, 125 processi APT | un host, split temporale |

- **Un solo tokenizer**, addestrato solo sul benigno di train di tutte le sorgenti (event 74, comm 159).
- **Mix a due livelli**: peso per sorgente (BETH 0,30, sgym 0,35, THEIA 0,35) e temperatura α = 0,5 per host dentro la
  sorgente (P5). Le sorgenti in-dominio per il sensore reale (Linux eBPF) sono BETH e sgym.
- **Finestre sovrapposte in valutazione** (stride L/2) con maschera di scoring: ogni evento è scorato una volta e ha ≥ 128 eventi di contesto.
- **Contesto padre** (comm del padre) come condizionamento opzionale; **domain dropout** per host di dominio ignoto.
- Gli attacchi non entrano mai in train: Stage A impara solo il normale.

**Sulle campagne (la leva principale, e dove contraddico):** gli 710 episodi d'attacco sgym non sono 710 campagne. Sono
estrazioni di una grammatica scritta da noi: contano per famiglia (9-10). Il conteggio onesto di unità indipendenti
è **~13-14** (3 BETH + 1 THEIA + 9-10 famiglie sgym), non 744. Integrare sgym e batch2 migliora la copertura di host e
i negativi difficili, ma **non** aggiunge campagne indipendenti. Per aggiungerle servono dati nuovi: QUT-DV25 (CC0, eBPF,
~7.100 pacchetti malevoli), DARPA TC E5, e un agente LLM red in sgym (X1). Nessuno dei tre è stato scaricato o
implementato: serve il tuo ok e verifica di rete/licenza.

## 3. Scoring

Eccesso di sorpresa per campo (NLL - H) → p-value conformal Mondrian per tipo di evento e per host (arretramento sul pool
della flotta) → e-process CUSUM, minimo-p Bonferroni, CUSUM per campo, novità d'identità globale e per host → ACAT →
massimo sulla sessione. Soglia per host. `host_controls` riporta sempre: AUROC globale, AUROC **dentro lo stesso host**
e AUROC di un segnale che conosce solo l'host (controllo oracolo).

Primo dato sul controllo: su BETH un segnale **host-only** fa **0,916** di AUROC (conferma l'ordine di grandezza del
0,888 già noto). Ogni risultato globale su BETH va letto accanto all'AUROC dentro host.

## 4. Cosa ho eseguito (solo CPU, nessun compute a pagamento)

- 23 test passano: causalità, equivalenza MoE con riferimento denso, LUT, conteggio parametri, equivalenza della codifica veloce con quella di riferimento su dati reali, mix, scorer, sessioni.
- Corpus reale costruito e addestramento di prova (modello da 0,9 M parametri, 400 passi) + valutazione BETH end-to-end. **Non sono risultati**: servono solo a provare il cablaggio.
- Avviso dal cablaggio: un modello quasi non addestrato (65 passi) ha già AUROC dentro host ≈ 0,85 su BETH, perché novità e statistiche d'identità portano da sole segnale. Quindi il controllo "modello non addestrato / n-gram" (E0) è obbligatorio prima di attribuire qualunque guadagno al modello.

## 5. Piano di esperimenti

| ID | Domanda | Costo | Regola di decisione |
|---|---|---|---|
| E0 | Quanto fa lo scorer con modello non addestrato e con n-gram? | minuti, CPU | baseline minima da battere dentro host |
| E1 | Lo scorer v3 batte quello di P1 sul checkpoint v1 (senza riaddestrare)? | minuti, CPU | AUROC dentro host e FPR per host a parità di dati |
| E2 | Contesto padre sì/no | sweep B contro A | differenza > 2 dev. std. fra seed |
| E3 | Varianza fra seed | sweep A, C, D | riportare media ± dev. std. |
| E4 | La taglia conta? small 15 M / full 68 M / xl 213 M | sweep E, A, G | se piatto, fermare la crescita di taglia |
| E5 | Trasferimento a famiglie mai viste | leave-family-out sgym | TPR@1% FPR su famiglia esclusa |
| E6 | Pesi del mix e α | 3 valori | scelta su valutazione per host |

## 6. La run su TPU

`sweep.py` esegue in sequenza A-G dentro un budget (default 450 min) e valuta ognuna con lo scorer v3. Perché uno
sweep e non un unico modello enorme: con ~7 M di eventi un modello grande vede gli stessi dati decine di volte
(tetto di 20 epoche), e P1 dice che la taglia non è il limite. Il tempo TPU compra ciò che manca: **seed ripetuti e ablazioni**.
Lancio dal PC: `python kaggle_run/launch_v3.py prepare ...` poi `push --yes`. Il notebook si ferma in 2 minuti se JAX non vede la TPU.

## 7. Limiti

Nessun checkpoint v3 addestrato esiste ancora. Un seed per tutte le prove locali. Il benigno sgym è generato da noi, quindi
un FPR su sgym è ottimistico. THEIA è un solo host. Il fattore "host" resta il confondente principale.
