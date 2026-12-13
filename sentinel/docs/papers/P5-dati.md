# P5. Piano dati e dataset

Fonte: artifact https://claude.ai/artifact/32Xh4KjFTBG8B1pqPfDmJS e note di progetto.

## Tesi

Il collo di bottiglia sono le **campagne d'attacco indipendenti** etichettate, non il volume di eventi: ne servono ~100 per famiglia di tecnica per stimare il TPR con ±0,08. I dataset pubblici Linux/FreeBSD di syscall/provenienza hanno ~4,3 miliardi di eventi ma solo decine di campagne.

## Fonti prioritarie

- **QUT-DV25** (eBPF, CC0; 7.127 pacchetti PyPI malevoli / 7.144 benigni; Harvard Dataverse doi 10.7910/DVN/LBMXJY).
- **DARPA TC E5** (THEIA, TRACE) via `pidsmaker download` in Parquet.
- BETH (in uso; 3 campagne), DARPA E3 THEIA (in uso), tracce sgym (744 episodi, grammatica unica).

## Licenze

| Dataset | Licenza |
|---|---|
| CasinoLimit, CAM-LDS, AInception | CC BY 4.0 |
| AIT-LDS v2 | CC BY-NC-SA (non commerciale) |
| LID-DS | non dichiarata (chiedere agli autori) |
| DEDALE, CICAPT-IIoT | non dichiarata |
| OTRF | ambigua (MIT/GPL) |

## Scelte proposte

Holdout per test di portabilità: DEDALE + CAM-LDS. Mixture temperature alpha = 0,5 per (sorgente, host). Dedup k = 50 copie per forma. Schema v1.1 con campo `labels.campaign_id`. Stage A piccolo entra in minuti su 2×T4 (TPU non necessaria); Qwen3-1.7B LoRA come teacher solo per semantica/etichettatura di finestre incerte/scripting d'attacco, non per la fisiologia.

## Prossimo passo (D1)

Contare le sessioni d'attacco indipendenti in BETH e il tasso di dedup dei dati scaricati prima di scaricare altro.
