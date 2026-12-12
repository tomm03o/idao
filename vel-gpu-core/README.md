# vel-gpu-core (importato da Gemini)

Porting su GPU (PyTorch/CUDA, `velgpu/`) e su JAX/TPU (`veljax/`) del mondo `vel-world` e del nucleo `velmind.core`,
scritto dall'agente Gemini (Antigravity) sul portatile dell'utente. Importato qui per essere riusato; **non è codice di Claude**.

Contenuto: solo sorgenti e test. Esclusi dati, risultati, checkpoint, log e gli script di lancio Kaggle (legati all'account).

## Stato verificato (audit di Claude, 2026-12-12)
- Esistono 7 test interni (`tests/test_velgpu.py`), non rieseguiti nell'import.
- **Nessun test differenziale contro `vel-world`**: la fedeltà è dichiarata nei commenti, non verificata.
- Il port JAX è semplificato (niente reazioni chimiche, lune, siccità) e non è mai girato su TPU (solo fallback CPU).
- Il benchmark "61× CPU" confronta W=64 mondi a griglia 128 con una baseline CPU scritta a mano (0,1814 giorni-mondo/s, griglia non indicata).
- Il mondo si genera con numpy sulla CPU; il ciclo sui tick è in Python (PyTorch), non fuso.

## Modifiche all'import
Tre percorsi assoluti locali sostituiti: `GPU_LOCK_PATH` (ora variabile `VEL_GPU_LOCK`, default `GPU_LOCK`),
`ROOT` e `ART_DIR` in `make_plots.py` (relativi al pacchetto). Nessun'altra modifica al codice.

## Uso
```
pip install torch numpy scipy matplotlib pytest
python -m pytest vel-gpu-core/tests -q      # richiede CUDA
```
