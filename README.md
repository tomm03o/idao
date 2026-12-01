# idao

Monorepo di ricerca. Ogni progetto vive in una cartella propria su un **branch dedicato**;
`master` contiene solo lo scheletro web ASP.NET Core (`idao/`, .NET 6) da cui il repository è partito.

> Il codice dei progetti **non è su `master`**. Per lavorare su un progetto fai checkout del suo branch.
> Su `master` la cartella `genomic-selection/` è stata rimossa dopo il merge della PR #1: la sua storia
> resta nel branch indicato in tabella.

## Mappa dei progetti

| Progetto | Cartella | Branch | Dominio | Stack | Ultimo commit |
|---|---|---|---|---|---|
| Harness scientifico e benchmark per agenti | `claude-science/` | `claude/bio-pharma-agent-sim-cf1e6c` | farmacologia computazionale, agenti, RL verificabile | Python, RDKit, SciPy, MCP | 2026-07-12 |
| Selezione genomica di embrioni | `genomic-selection/` | `claude/genomic-embryo-selection-01RYiyZiTFiBFAkRNdV1VC7v` | genetica statistica, predizione genomica | Python + C++ (Eigen, pybind11), PyTorch | 2025-12-13 |
| surgisim | `surgisim/` | `ccr-005d06a7-v60phb` | simulazione di tessuti molli, RL con safety shield, planning | Python, MuJoCo, Gymnasium, SAC | 2026-12-01 |
| habscan | `habitable-planets/` | `ccr-5ead2566-wu5wfg` | ricerca probabilistica di esopianeti abitabili | Python, Monte Carlo, LightGBM | 2026-11-27 |
| Primeva | `primeva/` | `ccr-e1d5e6e2-moibyb` | mondo voxel, creature, cervello cognitivo | C++, CMake, Blender | 2026-11-28 |
| Oil Discovery ML | `oil_discovery_ml/` | `claude/biomass-oil-extraction-model-Kd96U` | previsione di giacimenti petroliferi | Python, deep learning multi-task | 2025-12-27 |
| Scheletro web iniziale | `idao/` | `master` | — | ASP.NET Core Razor Pages, .NET 6 | 2025-12-14 |

```bash
git clone https://github.com/tomm03o/idao.git && cd idao
git fetch --all
git checkout claude/bio-pharma-agent-sim-cf1e6c
```

## I progetti in dettaglio

### Harness scientifico e benchmark per agenti (`claude-science/`)

Il progetto più sviluppato del repository: 31 commit, 96 file, **192 test che passano**
(verificati il 2026-12-01 in questa sessione, 19 s con `pytest`).

Tre strati:

1. **Libreria scientifica validata** (`claude_science/science/`): cheminformatica su RDKit
   (descrittori di Crippen, TPSA, regole di Lipinski e Veber, QED, SA score, fingerprint ECFP4 con
   screening per Tanimoto, filtri di alert strutturali); farmacocinetica su SciPy (modelli a 1 e 2
   compartimenti, analisi non compartimentale con Cmax/AUC/t½/CL/F, fit a 4 parametri logistici per
   l'IC50 con errore standard); analisi di sequenza (Needleman–Wunsch, Smith–Waterman, traduzione,
   ORF); struttura 3D (embedding ETKDGv3, energia e minimizzazione MMFF94).
2. **Moduli applicativi**: design molecolare de novo con Graph-GA, ottimizzazione bayesiana con GP
   su kernel di Tanimoto e predizione conformale, design di sgRNA CRISPR con scoring off-target CFD,
   strato di percezione multi-livello, RAG specializzato per tipo di dato (molecole, sequenze,
   letteratura), connettori con cache verso PubChem, ChEMBL, UniProt, RCSB PDB, Europe PMC.
3. **Harness e benchmark**: dodici ambienti auto-valutanti (sei di scienze della vita: `admet`,
   `screen`, `ic50`, `pkpd`, `variant`, `conformer`; quattro di numerica: `rootfind`, `optimize`,
   `quadrature`, `eigenvalue`), con politica esperta di riferimento come tetto e politica casuale
   come pavimento, punteggi normalizzati tra i due. Più: scaffold ipotesi→piano→esecuzione→conclusione,
   affidabilità best-of-N verificato senza training, pipeline di RL verificabile con 18 generatori di
   task e judges (`exact`, `numeric`, `log_fold`, `set_overlap`, `smiles`) con export SFT/DPO/RLVR,
   workspace in sandbox, console interattiva, admin web con viewer molecolare 3Dmol.js, server MCP.

```bash
cd claude-science && pip install -e ".[dev]" && pytest
python -m claude_science.admin --port 8765        # console web
python -m claude_science.mcp_server               # server MCP su stdio
```

### Selezione genomica di embrioni (`genomic-selection/`)

Core C++ (Eigen, pybind11) per i calcoli pesanti su 600K+ SNP — matrice LD, Gibbs sampler LDpred2,
GRM, fine-mapping SuSiE — e strato Python per i metodi informati dai pathway: GNN su KEGG e STRING,
transfer learning cross-specie da GWAS umani, mappatura strutturale inversa che parte dalle proteine
critiche (AlphaFold) per risalire al DNA con pesi di priorità, LDSC, quantificazione dell'incertezza,
transformer genomico e training multi-task. Include downloader per 1000 Genomes, UK Biobank GWAS,
KEGG e STRING, e un esempio end-to-end su dati bovini reali.

### surgisim (`surgisim/`)

Simulazione di tessuti molli condizionata dalla diagnostica, RL con supervisore di sicurezza e
planning con LLM per sotto-task chirurgici **solo su fantocci e tessuto ex vivo** (uso di ricerca,
non è un dispositivo medico). Meccanica dei tessuti con leggi Ogden, neo-Hookeana e Fung,
viscoelasticità quasi-lineare con aggiornamento di Prony esatto; modelli di lesione da presa e di
lacerazione da tensione; fisiologia con respiro, pulsazione, colpi di tosse ed emorragia; scena
MuJoCo con braccio SO-ARM100 e lembo deformabile; shield che non usa la ground truth del simulatore;
FEM iperelastico non lineare di riferimento; studio di sensibilità Morris; benchmark di controller
(esperto scriptato, planner a regole, SAC). Lo stato è dichiarato con onestà nel suo README: 66
parametri di cui 50 assunzioni, una contraddizione di 87× nella letteratura sulla rigidità epatica,
nessun hardware.

### habscan (`habitable-planets/`)

Pipeline che unisce i pianeti confermati e i candidati TESS e Kepler (circa 24 000 righe), propaga le
incertezze di misura con 2000 campioni Monte Carlo per pianeta (zona abitabile di Kopparapu 2014,
composizione di Zeng 2016, cosmic shoreline con storia XUV) e usa il ML solo dove esiste una verità
osservata: vetting dei candidati e probabilità di pianeta roccioso. Il README spiega perché un
classificatore addestrato su etichette "abitabile" sarebbe circolare, e lo dimostra a ogni esecuzione.

### Primeva (`primeva/`)

Survival e taming con creature ispirate ai dinosauri: mondo voxel SDF a 12,5 cm scavabile su un
continente grande come l'Italia, geologia stratificata, cervello delle creature con apprendimento
sociale, cultura, generazioni ed ereditarietà, genoma, dolore e attenzione, palestra RL (Arena),
rendering via Blender. Build con CMake, suite di test propria, CLI per bake del mondo, mappe, sezioni
geologiche ed export GLB.

### Oil Discovery ML (`oil_discovery_ml/`)

Rete multi-task che predice presenza e dimensione di riserve petrolifere da 9 feature geologiche
(accumulo di biomassa, pressione, attività tettonica, gradiente termico, roccia di copertura,
porosità, permeabilità), con database di 21 giacimenti noti, cross-validation a 5 fold e test set del
30% tenuto fuori dall'addestramento.

## Struttura dei branch

- `master`: scheletro web, base comune a tutti i branch.
- `claude/*`: branch di lavoro per progetto.
- `ccr-*`: branch di sessioni cloud recenti (surgisim, habscan, Primeva).

Ogni branch parte da `master` e aggiunge **una sola** cartella di progetto, quindi i branch sono
indipendenti e non conflittuali: si possono unire tra loro senza conflitti, se in futuro si vuole un
unico albero.

## Note

- Niente CI configurata e nessun README a livello di repository prima di questo: ogni progetto
  documenta sé stesso nel proprio README e, dove presente, in `docs/`.
- I dataset grandi sono esclusi via `.gitignore`; i downloader sono nei rispettivi progetti.
