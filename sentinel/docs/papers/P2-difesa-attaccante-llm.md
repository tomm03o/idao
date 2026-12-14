# P2. Difesa contro un attaccante LLM di classe Opus: footprint e diluizione

Fonte: artifact https://claude.ai/artifact/5TpSAjyKTAiQj8ZJtUMmRf. Codice e risultati: `../../defense_research/` (`e1_footprint.py`, `e1_results.csv`, `e2_dilution.py`, `e2_results.json`, `e2b_padding_law.py`, `e2b_results.json`).

## Domanda

Se l'attaccante è un agente LLM forte che conosce Sentinel, quali segnali non può evitare di lasciare, e quanto può costargli mimetizzarsi?

## E1: impronta dell'obiettivo (488 tracce reali sgym)

Tupla = (parent, comm, syscall, oggetto). Per ogni episodio si contano le tuple mai viste nel training benigno.
- Tutte le 78/78 esfiltrazioni verificate lasciano >= 14 tuple mai viste nella fase di obiettivo.
- Ma anche gli episodi benigni hanno mediana 28,5 tuple nuove: il conteggio globale non basta, serve **attribuzione per entità** (processo/sessione).
- Catene trovate dal red RL: 7/16 a impronta zero (es. `persist.bashrc` su devbox, obiettivo che si sovrappone al benigno).
- Bound teorico: la divergenza KL fra comportamento di obiettivo e benigno è >= log(1/p_G), dove p_G è la probabilità benigna dell'azione-obiettivo.

## E2: diluizione (padding con azioni benigne)

Setup: L = 20000, alpha = 0,01, K = 14, finestra 200, theta = 0,01, 1000 vite benigne, 400 attacchi. Rilevamento per padding di azioni benigne per azione maligna:

| Padding | soglia | finestra | CUSUM | e-process |
|---|---|---|---|---|
| 0 | 0% | 0% | 100% | 100% |
| 10 | 0% | 2,5% | 28,8% | 100% |
| 100 | 0% | 1,5% | 1,3% | 29,5% |
| 1000 | 0,5% | 0,8% | 1,5% | 0,5% |
| 10000 | 5,5% | 10,3% | 9,8% | 0,5% |

Falsi allarmi su vite benigne: soglia 0,9%, finestra 1%, CUSUM 1%, e-process 0,1%.

**E2b (legge del padding)**: l'e-process a mistura per entità (Ville) perde potere a m* ~ 1/theta ~ n_cal azioni di padding per azione maligna (theta 0,01: 100%→25,7% a m=100; theta 0,001: 28,7% a m=1000). Il mimetismo perfetto lo sconfigge: l'e-process è un **costo** per l'attaccante, non un muro.

## Verdetti

- "La ricognizione è inevitabile" è falso così com'è (un LLM ha un prior sull'ambiente); vale invece il bound sull'impronta dell'obiettivo.
- Il taint protegge dati in bulk, non piccoli segreti: servono **credenziali legate all'host**.
- Shell simulate da LLM falliscono: usare una microVM reale clonata con contenuto generato da LLM.

## Esperimenti proposti X1-X6 (Opus red agent in sgym)

Priorità: (1) credenziali legate all'host + allowlist execve, (2) e-process per entità, poi X2/X3, poi X1. Non ancora eseguiti.

---

## Aggiornamento 14 dicembre: X3 (e-process per entità su tracce reali)

Codice e risultati: `defense_research/x3_entity_eprocess.py`, `x3_results.json`, `x3_log.txt`, `x3_*_attacks.csv` (i csv per entità, ~6 MB l'uno, sono nella cartella condivisa e non nel repo). Catene dell'agente red di X1: `defense_research/x1_chains/`.

Setup A_mixed: 300 episodi di test, 49.580 entità (45.902 benigne, 3.678 evil), 230 episodi d'attacco.

| Metrica | Valore |
|---|---|
| Entità benigne in allarme | 0,80% |
| Episodi d'attacco con allarme | 97,4% |
| Allarme prima dell'obiettivo (episodi con goal, n=122) | 77,0% |
| Exfil verificate in allarme | 100% |
| Host con almeno un allarme benigno | 65% |
| Benigni deviati per radice | sshd 282, cron 146, python3 24, nginx 2 |

Per famiglia, l'allarme prima dell'obiettivo è 0% per backdoor, fileless e lateral, 87% per ransomware. Caveat: il 65% degli host ha almeno un falso allarme; gruppi di calibrazione piccoli non permettono p <= 1e-4 (servono >= 1e4 azioni); la scena benigna è generata. Variante con Mondrian per ruolo in `x3_*_mondrian_role_*`.
