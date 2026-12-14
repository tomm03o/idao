# Sentinel Forge v3 — stato al 2026-12-14 10:50 CET

## Run overnight
- Avviato ~02:58 da `~/sentinel_forge_v3_fixed` (WSL Ubuntu), 4 worker, 8 h, target 200M.
- **Terminato dopo 4,5 minuti per SIGTERM esterno** (log: "Signal SIGTERM received"). Non l'ho fermato io: probabilmente un `pkill -f overnight_forge` di un'altra sessione/utente.
- Risultato finale: 81 shard, 3.324.646 eventi (39.105 evil), 19 MB. 0 errori/WARN, 0 circuit breaker, nessuna dir temporanea residua.
- Tasso misurato ~10.800 ev/s con 4 worker.
- Il target di 200M NON è stato raggiunto (1,7%). Nessun run è attivo ora.

## Dove sono i dati (WSL Ubuntu, filesystem Linux)
- `~/sentinel_forge_v3_data_fixed/` (run corretto, 3,3M eventi)
- `~/sentinel_forge_v3_data/` (run precedente col bug parser `= 022`, 3,0M eventi: non mescolare)
- Codice corretto: `~/sentinel_forge_v3_fixed`, venv `~/forge_venv`.

## Audit: difetti corretti nella copia
1. Parser: `int(x, 0)` falliva su `= 022` e abortiva l'epoca.
2. mkdtemp dei workload mai cancellati -> ora TMPDIR per epoca, rimosso a fine epoca.
3. Resume sovrascriveva shard omonimi -> tag di run nel host_id.
4. Probe t1548 (chmod /etc/passwd) pericoloso come root -> rifiuto di girare come root.
Extra: controllo spazio libero reale di C: (/mnt/c) nel circuit breaker.

## Limiti noti
- Righe strace `<unfinished>`/`resumed` scartate; priv_tier/iso_bound/os_src costanti; conversione finestre ~700 MB RAM/50k finestre; eBPF non collegato alla pipeline (claim non verificabili); 500M+ eventi non realistici.
