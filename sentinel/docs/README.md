# Sentinel-MoE

Difesa continua neurale-formale contro attaccanti AI/LLM. Sentinel osserva i
syscall/eventi di sistema (eBPF), impara cosa è "normale" per ogni host e segnala
ciò che è sorprendente rispetto a quella normalità, combinando un'applicazione
rigida nel kernel (taint, blocco egress) con rilevamento statistico e neurale.

Ultimo aggiornamento: 13 dicembre 2026. Stato dettagliato: [STATO.md](STATO.md).

## Mappa del progetto

| Componente | Cos'è | Dove |
|---|---|---|
| **Sentinel Core F0** | Sensore + enforcement eBPF LSM (C + Rust), taint monotono, DLP di provenienza, strato statistico per cgroup (e-detector firmati), gate di fusione | `../archives/sentinel-core-f0.zip` (`sentinel/README.md`, `docs/ARCHITECTURE.md`, `docs/ASSESSMENT.md`) |
| **sgym** | Palestre RL: host Linux reali in sandbox + tracer eBPF, simulatore JAX distillato, league red vs blue | `../archives/sgym-rl-gyms-v2.zip (v1 accanto)` (`sgym/README.md`, `docs/RESULTS.md`) |
| **sgym_traces** | 744 episodi reali (16,07 M eventi, 10 famiglie d'attacco) in formato `sentinel.event.v1` | `../traces/` (solo README+manifest; dati in cartella condivisa, vedi DOVE_E_TUTTO) (README incluso) |
| **Pipeline ML (stpu)** | Tokenizer + modello a eventi (Stage A, next-event) in JAX/TPU | PC dell'utente: `vel-specie/sentinel_tpu` (non in questo repo) |
| **Ricerca difesa** | Esperimenti E1/E2 contro un attaccante LLM forte | `../defense_research/` |
| **Documenti di progetto** | Architettura v3/v4 (bozze), v5, piano dati | file nella cartella progetto + artifact (sotto) |

## Documenti

- [STATO.md](STATO.md): cosa esiste, cosa gira, risultati chiave, aperti.
- [papers/P1-rilevamento.md](papers/P1-rilevamento.md): rilevamento per processo vs per sessione.
- [papers/P2-difesa-attaccante-llm.md](papers/P2-difesa-attaccante-llm.md): difesa contro un attaccante LLM (E1/E2).
- [papers/P3-palestre-rl.md](papers/P3-palestre-rl.md): palestre RL e league red vs blue.
- [papers/P4-core-f0.md](papers/P4-core-f0.md): Sentinel Core F0 (kernel + statistica).
- [papers/P5-dati.md](papers/P5-dati.md): piano dati e licenze.
- [papers/P6-verifica-modello-e-probe.md](papers/P6-verifica-modello-e-probe.md): verifica v2 e probe su stati congelati.
- `../forensics-v2/`: script e report grezzi della verifica.
- [ASSEMBLAGGIO.md](ASSEMBLAGGIO.md): piano per il pacchetto finale portabile.

Artifact esistenti:
- Piano dati e dataset: https://claude.ai/artifact/32Xh4KjFTBG8B1pqPfDmJS
- Report rilevamento per processo: https://claude.ai/artifact/N6x39PrWcNrRBNy6jgBEpW
- Difesa contro attaccante LLM Opus 5.5: https://claude.ai/artifact/5TpSAjyKTAiQj8ZJtUMmRf
- Sentinel v5 (architettura completa, gate G1-G7): https://claude.ai/artifact/JVkLu92o842YM4SzfpFTSm

## Idea in una pagina

1. **Il kernel dice no ai casi certi.** Taint monotono: chi ha letto un segreto non
   può mandare dati all'esterno, neppure via pipe, fork, exec, socket unix.
2. **La statistica copre ciò che il kernel non vede.** Volume di egress per cgroup,
   p-value conditional-validi, e-detector (Shiryaev-Roberts, PFA), ancorati a un
   "Golden Pool" firmato che non si adatta online.
3. **Il modello neurale misura la sorpresa.** Stage A impara la normalità degli
   eventi; lo score è la NLL del prossimo evento. Calibrazione per host.
4. **La sessione conta più del processo.** Gli attacchi sono fatti di processi
   singolarmente normali: guardare l'intera sessione e i segnali di "prima volta"
   (tuple mai viste per quell'host) sposta l'AUROC su THEIA da ~0,77 a ~0,94.
5. **Il collo di bottiglia sono le campagne indipendenti**, non il numero di eventi.

## Avvertenze (leggere)

- Un solo seed per quasi tutti gli esperimenti: differenze di pochi punti non sono significative.
- Le tracce sgym vengono da 46 primitive scritte da noi: 577 attacchi = molte estrazioni da UNA grammatica, non 577 campagne reali.
- L'FPR misurato su traffico benigno generato è ottimistico.
- La bozza v4 (PDF) contiene probabili CVE inventate: nulla nel design ne dipende.
