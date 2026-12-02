# Self-recursive learning (SRL) per la risposta delle cellule alle perturbazioni

## Domanda
Prevedere la risposta trascrizionale (log2 fold-change su ~8.000 geni) al knockdown CRISPRi di un gene **mai
perturbato** in K562, e migliorare il sistema in modo ricorsivo senza nuovi dati di laboratorio, con un giudice
esterno fatto di misure reali che il ciclo non vede mai.

## Dati e pulizia (`cg/datasets.py`, `cg/genes.py`)
Fonte: tabelle di differential expression di Nadig et al. 2025 (*Nature Genetics*) su 5 screen Perturb-seq
(K562, RPE1, HepG2, Jurkat essenziali; K562 genome-wide), con log2FC **e errore standard** per ogni voce.

| passo | effetto misurato |
|---|---|
| simboli HGNC (precedenti/alias → approvati; Ensembl → simbolo) | 68–281 perturbazioni per screen recuperate, altrimenti perse |
| knockdown falliti (bersaglio misurato con z > −2) | scartati 59 (K562) … 200 (Jurkat), 1.161 (genome-wide, 13%) |
| soglia di fenotipo calibrata (\|z\| > 5; con \|z\| > 3 il caso dà ~21 geni per perturbazione) | "forti": 969/1.997 K562, 1.755/8.700 genome-wide |
| shrinkage empirical-Bayes per gene | fattore mediano 0.003–0.32: la maggior parte delle singole LFC è rumore |

Addestramento sulle LFC ridotte; valutazione sempre sulle LFC grezze.

## Split (`cg/splits.py`), fissati prima di ogni risultato
- **T1**, gene mai visto: hash del simbolo → 80/10/10, identico in tutti gli screen.
- **T1m**, moduli del grafo interi esclusi.
- **T2**, gene misurato in altre linee cellulari ma non in K562.

Validazione e test sulle perturbazioni con fenotipo. Tutti gli iperparametri sono scelti sulla validazione.

## Provenienza del grafo
Il grafo di CellGemma è al 98.7% contenuto in STRING v12 (combined ≥ 400, mediana 764). È conoscenza a priori
e non una fuga dai dati Perturb-seq. La baseline "media dei vicini STRING/KG" è la più forte di letteratura nel nostro confronto.

## Risultati (test, 110 geni mai visti, metriche su LFC grezze)
Vedi `results/srl/evidence_results_*.md`.

| metodo | Pearson Δ | top-20 DE | specifico top-200 | direzione | R² pesato | retrieval ↓ |
|---|---|---|---|---|---|---|
| media | 0.230 | 0.292 | 0.000 | 67.5% | 0.033 | 0.500 |
| lineare (Ahlmann-Eltze 2025) | 0.273 | 0.399 | 0.280 | 75.1% | 0.068 | 0.386 |
| vicini KG/STRING | 0.384 | 0.596 | 0.575 | 89.0% | 0.184 | 0.174 |
| **evidenza + attenzione** | **0.422** | **0.634** | **0.615** | **91.9%** | **0.257** | **0.138** |
| idem, T2 (gene misurato in altre cellule) | 0.429 | 0.661 | 0.642 | 93.9% | 0.274 | 0.099 |
| idem, T1m (moduli esclusi) | 0.417 | 0.658 | 0.629 | 92.3% | 0.247 | 0.128 |

## SRL, primo tentativo: auto-training. Rifiutato dal giudice
Il maestro etichetta 2.500 geni mai misurati in K562; la verifica (accordo tra membri dell'ensemble ≥ 0.85)
ne accetta 2.479. Lo studente peggiora: validazione 0.6185 → 0.5913, giro rifiutato. Il test peggiorava allo
stesso modo (0.638 → 0.607). Le pseudo-etichette erano medie della stessa evidenza: camera dell'eco.
L'accordo tra membri dell'ensemble non è una verifica, perché condividono i dati.

## SRL, secondo tentativo: co-training tra viste indipendenti (`srl/cotrain.py`)
- **Vista A:** evidenza dal grafo e dagli screen.
- **Vista B:** testa ridge sugli stati interni di CellGemma (residuo al layer 27 + lettura densa), cioè
  conoscenza da pre-training su altri dati.

Una pseudo-etichetta è accettata solo dove A e B concordano. A impara da B, e B (una chirurgia sulla testa di
CellGemma) impara da A. Il giudice di validazione decide ogni giro.

## Palestre (`gyms/`)
`prediction`, `context`, `lab` (selezione degli esperimenti con misure nascoste), `agent` (LLM che usa
CellGemma come strumento).

Nel laboratorio, partendo da 150 geni misurati, 400 esperimenti scelti per copertura del grafo migliorano
l'obiettivo di +0.099, contro +0.020 a caso (5×).

Partendo invece da 1.577 geni, aggiungere misure genome-wide **peggiora** un predittore non calibrato
(−0.04 con selezione mirata). Lo stesso predittore calibrato per affidabilità torna neutro: più dati aiutano
solo se pesati per qualità.
