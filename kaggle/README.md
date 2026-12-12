# Vel su Kaggle (2×T4 e TPU v5e-8)

Tutto lo stack (mondo `vel-world`, mente `vel-mind`, esperimenti `emergence_lab`) gira su
Kaggle con due notebook. Ognuno inizia con un'autoverifica, e un solo comando dal tuo PC li
lancia, li segue e scarica i risultati.

## Dove va il calcolo (perché è fatto così)

| Parte | Legata a | Dove gira su Kaggle |
|---|---|---|
| Mondo Vel (numpy, ~20 ms/tick con 24 agenti) | CPU | processi paralleli, un core ciascuno |
| Nucleo (Sistema 1): rete da ~2e5 parametri, PPO | CPU | dentro gli stessi processi |
| Pre-addestramento filogenetico (molti mondi) | CPU | centinaia di processi, pesi fusi con FedAvg a ogni round |
| Sistema 2: LLM che consiglia | acceleratore | vLLM su 2×T4 (fp16) o vLLM-TPU sugli 8 chip v5e |

Un chip TPU o una GPU **non** accelerano il nucleo. Con 2e5 parametri e batch di 24 agenti, il
costo di lancio dei kernel supera il calcolo, e il mondo resta su CPU comunque. Per questo
non c'è un port JAX: riscrivere il simulatore in JAX vorrebbe dire settimane di lavoro per un
guadagno che oggi non serve. La risorsa che conta sulla TPU v5e-8 è l'host: 224 vCPU e 384 GB
secondo Google (ct5lp-hightpu-8t). Il notebook misura quelli veri e dimensiona i worker di
conseguenza.

## Cosa fa ciascun notebook

**`notebooks/vel_tpu_v5e8.ipynb`** (acceleratore TPU v5e-8, budget 8,5 h):

1. **autoverifica**: hardware, installazione, test del nucleo e del mondo, secondi per giorno di mondo;
2. **vLLM-TPU in background**: Qwen3-8B-Base, tensor parallel 8. Si installa e compila mentre gira il punto 3;
3. **pre-addestramento filogenetico** sul 45% del tempo:
   - centinaia di episodi in parallelo per round, poi fusione dei pesi;
   - alla fine il test pulito: priore contro pesi casuali, su semi mai visti, a pesi fermi, con Wilcoxon appaiato;
4. **ablazioni del nucleo**, 20 semi appaiati per condizione:
   - `core`, cioè il nucleo con priore, pulsioni innate e fitness inclusiva;
   - `no_prior`, `no_drives`, `no_kin`, `silent`, `scrambled`, `frozen`.

   I giorni simulati si adattano al tempo rimasto;
5. **banco e Sistema 2** sui chip: `llm` / `permuted` / `zeroed` a parità di costo di pensiero;
6. **raccolta**: `summary.json`, i rapporti di emergence_lab, `prior.pt` e un archivio leggero.

**`notebooks/vel_t4x2.ipynb`** (acceleratore GPU T4 x2, budget 11 h):

1. **autoverifica**;
2. **vLLM** in un venv separato, con `--dtype half` perché le T4 non hanno bf16.
   - Fino a circa 4B di parametri gira un motore per GPU: due motori indipendenti, senza NCCL su PCIe.
   - Oltre (per esempio un AWQ da 7-8B) usa il tensor parallel su 2 GPU.
3. **banco**: richieste sagomate come quelle dei Vel, con concorrenza 1-64 e regex vincolata;
4. **Sistema 2 contro le ablazioni**. Se colleghi l'output del notebook TPU, il nucleo parte dal `prior.pt`;
5. **ablazioni piccole** con i 4 vCPU, solo se c'è un priore;
6. **raccolta**.

Riferimento per le prestazioni: sul portatile (RTX 4060, Qwen3-1.7B-Base bf16, nessun motore di
servizio) il banco ha misurato 2,0 req/s a batch 16. Altri hanno misurato vLLM 0.30 su 2×T4 con
Qwen2.5-7B-AWQ: 3,4 req/s con TP=2 e 3,0 con DP a 32 richieste concorrenti. Il banco del
notebook dà il numero vero per il nostro carico.

## Lancio automatico dal PC (consigliato)

Una volta sola:

```bash
pip install kaggle
mkdir -p ~/.kaggle && printf '%s' 'IL_TUO_TOKEN' > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```

Su Windows il file va in `C:\Users\<utente>\.kaggle\access_token`. L'account deve avere il
telefono verificato, senza il quale niente internet né acceleratori nei notebook.

Dalla radice del repository (branch `claude/project-thread-b9v6ol`), oppure dalla cartella `vel_kaggle/` dello zip (stessi comandi, con `kaggle_run.py` al posto di `kaggle/kaggle_run.py`):

```bash
# 1) TPU: pre-addestramento, ablazioni, Sistema 2 sui chip
python kaggle/kaggle_run.py all --target tpu --user <utente_kaggle>

# 2) T4: Sistema 2 servito con vLLM, partendo dal priore prodotto dalla TPU
python kaggle/kaggle_run.py all --target t4 --user <utente_kaggle> --prior-from <utente_kaggle>/vel-tpu
```

`all` fa queste cose in ordine:

1. impacchetta il commit corrente in un dataset **privato** `vel-stack-code`;
2. spinge il notebook come kernel **privato** con l'acceleratore giusto;
3. segue l'esecuzione;
4. scarica tutto in `kaggle_out/<target>/` e stampa il riassunto.

Altri comandi: `push`, che lancia e non aspetta; `status`; `wait`; `pull`. Opzioni utili:

- `--budget-h`;
- `--model`, per esempio `Qwen/Qwen3-4B-Base`;
- `--seeds`;
- `--no-llm`, per la sola CPU sulla TPU;
- `--target tpu6`, per la TPU v6e-8 se il tuo account la vede.

Quote: circa 30 h/settimana di GPU e circa 20 h di TPU. Le sessioni durano al massimo 12 h (T4)
e circa 9 h (TPU), e il budget di default resta sotto questi limiti.

## Lancio a mano dall'interfaccia Kaggle

1. Crea un dataset privato `vel-stack-code` e caricaci `vel_stack.tar.gz` (è nello zip, oppure
   `python -c "import sys; sys.path.insert(0,'kaggle'); import kaggle_run as k; from pathlib import Path; k.build_code_archive(Path('pkg'))"`).
2. Importa il notebook (`File → Import notebook`) e collega il dataset (`Add Input`).
3. Imposta Accelerator su `GPU T4 x2` oppure `TPU v5e-8`, Internet `On`.
4. `Save Version → Save & Run All (Commit)`. I risultati finiscono nella scheda Output
   (`vel_results/`).

## Cosa guardare nei risultati

- `selfcheck.json`: se `ok` è falso, il notebook si è fermato prima di spendere ore e `problems` dice perché;
- `phylo.json`:
  - `curve` dà agenti-giorno, nascite, concepimenti e morti per violenza per round;
  - `eval` è il test priore contro casuale (differenza appaiata e p di Wilcoxon);
- `runs/kaggle_core_ablation/report.md`: claim fissati prima dei run, contro i null;
- `runs/kaggle_system2/report.md`: il consiglio del LLM è causale?
  - `llm` deve battere sia `permuted` che `zeroed`;
- `bench.json`: richieste al secondo misurate e agenti sostenibili con il nostro carico.

## Cosa non è collaudato

Il codice è stato eseguito per intero su CPU nel container di sviluppo: autoverifica,
pre-addestramento parallelo, ablazioni, metriche, rapporto e raccolta. Il container però non
raggiunge Kaggle e non ha GPU né TPU, quindi tre parti non sono provate:

- l'installazione di vLLM 0.30 su T4;
- `vllm-tpu` su v5e: installazione e supporto della decodifica vincolata;
- i nomi dei dispositivi TPU nel container Kaggle.

Il primo lancio fa da collaudo. Ogni fase scrive il suo esito in JSON, e una fase che fallisce
non blocca le altre.
