# P6. Verifica del modello v2 e testa supervisionata sugli stati congelati

Fonti: thread "Verificare il modello v2 di Gemini" e "Rendere il modello efficace contro gli attacchi"; report grezzi in `../../forensics-v2/` (`forensic_report_probe_loho.txt`, `forensic_report_gym_probe.txt`, `forensic_report_raw.txt`). Codice e checkpoint sul PC (`sentinel-stage-a-lab`, `vel-specie`), non nel repo. Un solo run per configurazione; intervalli di confidenza bootstrap sui processi, ottimistici (processi della stessa campagna non indipendenti).

## Domanda

Gli stati interni dello Stage A (v1 = checkpoint small, v2 = modello proposto da Gemini) contengono un segnale di attacco leggibile con una testa lineare, e si trasferisce fra fonti diverse?

## Risultati (AUROC per processo, probe lineare su stati congelati)

| Test | Risultato |
|---|---|
| Leave-one-family-out dentro gym (9 famiglie) | 0,97-1,00 per famiglia, media 0,99 (conteggi evento+comm: 0,77-0,91) |
| Train gym, test gym2 (altro batch, benigni più vari) | 0,98-1,00 per tutte e 9 le famiglie |
| Train BETH, test gym | 0,54-0,68 (quasi a caso) |
| Train gym, test BETH | v1: host 105 0,88-0,93, host 4 0,92-0,93, host 217 0,76-0,80; v2: 217 0,60-0,65, host 4 0,40-0,63 |
| Aggiungere gym al training BETH | non aiuta; v2 peggiora (217: 0,78 → 0,67-0,70; host 4: 1,00 → 0,77-0,90) |
| Leave-one-host-out BETH (processi) | host 105: v1 0,984 (TPR@1% 87%); host 4: 1,000; host 217: 0,80 (TPR@1% 46%) |
| Non supervisionato (v2 e-process, v1 raw max) | 105: 0,94 / 0,89; 217: 0,66 / 0,55 |

## Lettura

- Dentro la stessa fonte la separazione è quasi perfetta, ma il gym è un simulatore: benigni e attacchi condividono la firma di generazione, quindi 0,99 dice poco sul mondo reale.
- Fra fonti crolla: con il tokenizer BETH l'80% dei `comm` del gym finisce in UNK, e "evil" non significa la stessa cosa nelle due fonti.
- **v2 si trasferisce peggio di v1**: non adottarlo come base senza altri test.
- THEIA lasciato fuori (eventi in stile DARPA, non syscall eBPF; il tokenizer BETH li manderebbe in UNK). Test separato di trasferimento: THEIA 0,60 → 0,854 con modello micro addestrato sulla palestra.
- Servirebbe uno Stage A addestrato su dati misti con tokenizer condiviso: è un training vero, non fatto.

## Confronto con P1

Coerente: i segnali nello stato interno esistono, ma la calibrazione e la generalizzazione fra fonti restano il problema; il numero di campagne indipendenti è il limite.
