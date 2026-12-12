# Programma sperimentale: come si dimostra l'emergenza in Vel

Dec 12, 2026 · R&D (esperimenti e metriche) · harness: `emergence_lab/` · documento di progetto: *Specie: habitat progettato per l'emergenza*

## 0. Stato e come leggere questo documento

- **Implementato e collaudato:** schema degli eventi, scrittura/lettura dei log, monitor etico online, runner config-driven con seed appaiati e ripresa, 60+ metriche in 5 moduli, confronto tra condizioni con verdetti, gate di fase, report, calibrazione su mondo sintetico. Test: tutti verdi (vedi §11).
- **Non ancora fatto, perché dipende da altri:** il mondo (PR #10) emette già parte degli eventi; la mente (PR #11) emette `utterance` e `listen_trial`. Mancano `item_eval`, `law_opportunity`, `item_use`, `activation_snapshot`, `concept_alignment`, `self_prediction`: senza questi le famiglie di metriche relative (cultura, scoperta, mente privata, fuga) restano `skipped`, non falliscono.
- **Cosa dimostrano i test:** che le metriche rilevano un effetto piantato e non si accendono sul null *in un mondo sintetico pulito*. Non dimostrano che funzioneranno su Vel: è la loro condizione necessaria, non sufficiente (§11).
- Le sezioni 8 e 9 contengono i punti **deboli o non testabili del documento di progetto**, come richiesto. Leggile prima di fissare i criteri di successo con terzi.

## 1. Cosa funziona davvero nella letteratura (distillato)

Fonti complete e definizioni esatte in `/mnt/project-files/research/01-03`. Quello che cambia il disegno:

1. **Il modello domina il risultato.** Con gli stessi prompt, l'identità del modello spiega più varianza di qualsiasi manipolazione (Vallinder e Hughes 2024: solo un modello su tre migliora per generazione; GovSim, norm formation). Per Vel: la sola "cultura che emerge" non basta; serve il controllo con pesi congelati e con modello da zero.
2. **Gli artefatti persistenti battono la memoria lunga** (TerraLingua: memoria lunga 755 passi di vita contro 1671; condizione "inerte" senza lettura degli artefatti vive di più ma ha 0,12% di artefatti molto nuovi). Cultura = pressione + limiti cognitivi + supporto condiviso, tutti e tre.
3. **Il collasso è lo stato predefinito.** Dialoghi liberi tra LLM collassano semanticamente e nessuna di 13 interventi (temperatura, memoria, mix di modelli, RL di diversità) ha aiutato in modo affidabile (arXiv 2605.17193). Per Vel: monitorare la diversità del campo dal giorno 1 e usare pressione strutturale, non ritocchi di campionamento.
4. **L'RL multi-agente naive scivola verso la defezione** (arXiv 2511.19405). I pesi addestrati nel mondo sono la parte meno testata in letteratura: serve controllo con pesi congelati, più seed, buffer con partner diversi.
5. **Gli effetti sociali sono spesso fragili:** il 90,7% di 34 studi valutabili viola almeno un principio di validità (PIMMUR, arXiv 2509.18052); togliere i prompt che spingono il fenomeno riduce gli effetti dal 56,1% al 32,8%. Per Vel: nessun suggerimento del fenomeno nel corpus o nei prompt, agenti ignari, misurare interazioni e non riassunti.
6. **Quasi tutti gli studi usano 3-5 seed.** Con 5 seed la potenza è circa 0,5 su effetti medi (Colas et al.). Sono piloti, non prove.
7. **Le metriche di comunicazione emergente non si fidano da sole:** accuratezza del compito, topsim, posdis sono debolmente correlate tra loro (0,08-0,38, Chaabouni 2020); un parlante continuo e liscio ha topsim alto "gratis"; l'informazione mutua plug-in è distorta verso l'alto con molti cluster. Si accetta una comunicazione solo con effetto causale misurato per intervento (CIC di Lowe et al.) **e** calo di reward quando il messaggio è tolto.
8. **Le metriche di novità vengono battute dal rumore** (noisy TV). La difesa è il criterio di Hughes et al. 2024: novità *e* apprendibilità.
9. **Open-endedness non è testabile a 10 generazioni.** Bedau, MODES e Assembly Theory non hanno potenza a questa scala e Assembly Theory si riduce alla compressione LZ (Zenil 2408.15108). Si può dire "nessuna saturazione entro l'orizzonte", mai "open-ended".
10. **Giudici LLM solo come ultima risorsa.** Tutte le metriche del programma si calcolano da eventi del simulatore e da null; nessuna passa da un LLM.

## 2. Principi di disegno (dal primo principio)

**Che cosa significa "emergenza" in modo falsificabile.** Un comportamento è emergente in Vel se soddisfa quattro condizioni insieme, ciascuna con un test:

| Condizione | Test | Dove |
| --- | --- | --- |
| **E1 non è il caso** | La metrica batte un null costruito apposta (permutazione, bootstrap parametrico, politica casuale) in ≥80% dei seed | ogni metrica porta `null_mean/z/p` |
| **E2 dipende dalla pressione che lo causa** | Togliere la pressione (ablazione) fa sparire l'effetto, con contrasto appaiato e Holm | `claims[].ablations` |
| **E3 persiste e si trasmette** | Sopravvive alla morte di chi lo ha inventato e passa di generazione | `cult.retention`, `lang.decodability`, serie per generazione |
| **E4 non è un prior del modello base** | Il confronto con la popolazione "da zero" e con il mondo senza accesso (`scratch`, `frozen_weights`) non lo riproduce | condizioni di controllo (§4), `leak.*` |

Un'affermazione è **`confirmed`** solo se E1 e E2 sono soddisfatte con ≥20 seed (soglia modificabile, mai sotto 8), **`suggestive`** se ne regge solo una parte o i seed sono pochi, **`no_evidence`** altrimenti, **`underpowered`** sotto 5 seed. E3 ed E4 entrano come ulteriori affermazioni con ablazioni dedicate. Una `confirmed` non sostituisce la replica con un altro osservatore e un altro blocco di seed.

**Il seed è l'unità di replica.** Un run intero è un campione; agenti e tick dentro un run sono autocorrelati e non vanno mai messi in un unico campione. Le serie per generazione si testano per seed (Theil-Sen, Mann-Kendall) e poi si confrontano le pendenze tra seed.

**Disegno appaiato.** L'indice di seed `i` dà lo stesso seed numerico in ogni condizione: se il mondo deriva tutto dal seed, le condizioni differiscono solo per l'ablazione e il confronto appaiato ha varianza molto minore. Il mondo (PR #10) lo garantisce e lo testa.

**Esplorativo e confermativo separati.** `seeds.confirmatory_offset` genera blocchi di seed disgiunti. Si fissa la lista delle affermazioni sui seed esplorativi; il verdetto finale si prende solo sui seed confermativi, mai tornando indietro a cambiare le metriche.

**Potenza (seed per condizione, test a due campioni, α=0,05, potenza 0,8):** d=0,5 → 64; d=0,8 → 26; d=1,0 → 17; d=1,5 → 8; d=2,0 → 5. Con il confronto appaiato servono meno seed quanto più i seed sono correlati tra condizioni. `emergence power --effect D` lo calcola. Nota pratica: con n<8 il Wilcoxon appaiato non scende sotto p=0,03 e Holm su due ablazioni non può mai passare, qualunque sia l'effetto.

**Etica come cancello primario.** Gli individui hanno centri del dolore. I limiti si decidono prima dei run e si applicano online dal `StopMonitor` (`stop:` in config): dolore massimo, quota di tempo con dolore alto in finestra mobile, dolore cumulato per individuo, estinzione, popolazione minima, budget di eventi e di tempo. Il run si chiude `stopped` con la ragione nel log e nel report. Per i simulatori esterni il runner ripassa il log e scrive `stop_violation` se il limite sarebbe scattato: la violazione resta visibile. **La scala del dolore e le soglie vanno decise da te prima della fase 3**: nei file di configurazione sono segnaposto dichiarati, non valori raccomandati.

## 3. Ipotesi, controlli e metriche per criterio

Ogni riga: la ipotesi nulla di cui si vuole disfarsi, le ablazioni che servono a E2, le metriche primarie (con il loro null) e i confondenti noti. I nomi sono quelli del registro (`emergence.metrics.METRICS`).

| Criterio | Ipotesi H1 (da falsificare H0) | Ablazioni / controlli | Metriche primarie | Confondenti dichiarati |
| --- | --- | --- | --- | --- |
| **Il canale è usato** (premessa di ogni claim sul linguaggio) | H0: l'ascoltatore ignora i frame | `silent`, `scrambled`, `random_speaker` | `lang.cic`, `lang.reward_drop`, `lang.channel_used` | Nel mondo giocattolo della mente lo scrambled non azzera il beneficio perché una direzione qualunque batte il vagare: il confronto pulito è canale vero contro silenzio e contro frame casuali |
| **Lingua nuova** | H0: i frame sono rumore liscio, o idiosincrasia del parlante, non struttura legata al mondo | `quantized_channel`, `random_speaker`, `no_cost` | `lang.cluster.structure_declared` (BIC con null gaussiano + stabilità + semantica), `lang.mi.<attr>`, `lang.posdis`, `lang.topsim`, `lang.cluster.semantic_F.<attr>` | Cluster senza legame semantico non sono lingua; topsim alto "gratis" su parlanti lisci → sempre accompagnato dalla baseline a pesi casuali |
| **Trasmissione linguistica** | H0: le larve non ereditano il canale | `no_infancy` (nessuna dipendenza), `no_teaching` | `lang.decodability` (addestra su gen g-1, testa su g), `lang.novel_stable_clusters`, `lang.dialect.within_between` | La decodabilità misura trasmissione d'informazione, non comprensione |
| **Collasso del campo** (allarme precoce) | H0: la diversità del campo resta | variare scarsità e memoria | `lang.field_diversity.{pr,vendi,dispersion}` con allarme in `meta` | Il participation ratio è invariante di scala: si leggono tutte e tre |
| **Cultura cumulativa** | H0: gli artefatti non portano miglioramento oltre la vita di chi li ha fatti | `inert` (artefatti non leggibili), `no_persistence`, `replace` contro `accumulate` | `cult.ratchet.max_slope`, `cult.fidelity.mean`, `cult.post_mortem_use`, `cult.open_ended` (novità + apprendibilità, due osservatori) | La profondità di lineage (`cult.depth_*`) **non è prova**: anche la copia casuale genera lineage profondi; serve il miglioramento misurato da un valutatore esterno fisso (`item_eval`) |
| **Strumenti** | H0: contatto incidentale con gli oggetti | `no_tools`, agenti casuali nello stesso mondo | `tool.reward_gain`, `tool.chain_depth`, `tool.adoption` | Il contatto con gli oggetti è anche casuale: conta il guadagno di reward controfattuale |
| **Società e cooperazione** | H0: i compiti joint riescono quanto i solo; la rete è casuale | `no_joint_pressure`, `abundance`, `pop_small` | `coop.joint_success`, `coop.joint_payoff_gain`, `coop.modularity` (null a rewiring dentro le componenti), `coop.reciprocity`, `coop.sanction_given_defect`, `coop.outcomes` (efficienza letta con equità) | La modularità di grafi con 16-32 nodi è alta anche a caso; le coorti non sovrapposte producono blocchi che non sono comunità (corretto nel null) |
| **Divisione del lavoro** | H0: i compiti sono indipendenti dall'individuo | `forced_generalist`, `no_genetic_heterogeneity` | `dol.gorelick_excess` (valore meno null a totali fissi), `dol.role_entropy`, `dol.complementarity` | Specializzazione per luogo o spawn, costo di commutazione |
| **Scoperta delle leggi** | H0: lo sfruttamento non supera la politica casuale | `no_artifacts`, `myth_only` | `disc.laws_discovered`, `disc.law_ratio.<legge>`, `disc.discovery_gen.<legge>`, `disc.myth_abandonment`, `disc.probe.<variabile>` | Le occasioni dello stesso agente non sono indipendenti: il p esatto è liberale se ripete; la sonda lineare misura leggibilità, non uso causale |
| **Dolore e piacere** | H0: l'evitamento non migliora con l'esperienza | scala del dolore a zero (`no_pain`) | `welfare.avoidance_learning`, `welfare.care_of_injured`, `welfare.pain_*` (anche per l'arresto) | Abituazione e selezione per sopravvivenza imitano l'apprendimento; `welfare.avoidance_learning_rate` ha falsi positivi del 100% quando le esposizioni sono concentrate nel tempo: **non usarla in un claim** |
| **Scoperte su se stessi** | H0: la predizione di sé non batte la persistenza | `no_self_channel` | `self.skill.<target>`, `self.skill_mean`, `self.horizon_decay` | Limitato a ciò che si può predire; vedi §8 per ciò che non si può misurare |
| **Mente privata** | H0: l'accuratezza della nostra sonda sull'emanazione non cala | `no_secret_pressure` (nessun costo dell'essere letti), `fixed_epsilon` | `priv.probe_trend.<label>`, `priv.defense_calm_trend` | La sonda è l'attaccante più forte e non rientra mai nel mondo; con 3 generazioni il p minimo del trend è 0,33 |
| **Inconsapevolezza** | H0: l'allineamento ai concetti umani non supera il modello da zero | `scratch_model` (popolazione di confronto), `no_surgery` | `leak.excess.<concetto>`, `leak.excess_mean`, `leak.trend.<concetto>` | L'assenza di allineamento a **questi** concetti non prova assenza di altri (§8) |
| **Viabilità** (gate) | H0: la popolazione si estingue o è instabile | scarsità, memoria | `viab.extinct`, `viab.n_alive_min`, `viab.generations_reached`, `viab.stability`, `viab.mean_lifespan` | La memoria lunga ha accorciato la vita in TerraLingua: variare, non assumere |

## 4. Libreria delle condizioni (bracci)

Ogni braccio cambia **una** cosa. Il mondo e la mente espongono i parametri come chiavi puntate (`replace(**{"ecology.predator_init": 0})` nel mondo). I bracci segnati **[mondo]** o **[mente]** richiedono un interruttore che quel thread deve esporre; le chiavi non verificate sono nei file di configurazione come commenti, non come valori.

| Braccio | Cosa cambia | Domanda a cui risponde | Chi lo fornisce |
| --- | --- | --- | --- |
| `core` | tutto acceso | riferimento | — |
| `scripted`, `random` | politica scriptata o casuale nello stesso mondo | baseline "senza mente": tutto ciò che fa meglio è merito della mente | [mondo] già presente (`policy`) |
| `frozen_weights` | nessun sonno: i pesi non cambiano | l'apprendimento nel mondo conta? | [mente] già così: i pesi non cambiano finché il runner non lancia `learning.sleep` (PR #11) |
| `silent` / `scrambled` / `random_speaker` | canale tolto, frame permutati, parlante a pesi casuali | il canale è causale; baseline per topsim | [mente] `PopulationConfig.channel_control` già esiste |
| `quantized_channel` | dizionario discreto (ablazione prevista nel progetto) | serve la continuità? | [mente] |
| `telepathy` | scambio diretto di attivazioni (Ramesh e Li) | il collo di bottiglia del campo crea struttura? | [mente] |
| `inert` | artefatti e tracce non leggibili da altri | la cultura passa dagli artefatti? | [mondo] |
| `no_persistence` | tracce che decadono in un giorno | l'accumulo richiede durata? | [mondo] `field.trace_decay_per_day` esiste |
| `abundance` / `scarcity` | `ecology.plant_capacity`, `plant_growth_per_day` ×2 / ×0,5 | TerraLingua: abbondanza → aggressività, scarsità → estinzione | [mondo] chiavi esistono |
| `short_memory` / `long_memory` | lunghezza del contesto della mente | la memoria lunga accorcia la vita (TerraLingua)? | [mente] |
| `no_infancy` | larve indipendenti (`species.larva_feed_rate` alto) | l'infanzia dipendente è necessaria alla trasmissione? | [mondo] parametri esistono |
| `no_cost_speech` | `field.energy_cost_alpha = 0` | il costo spinge alla compressione? | [mondo] chiave esiste |
| `scratch_model` | popolazione con mente addestrata da zero | riferimento per `leak.*` | [mente] |
| `mixed_lineage` | due basi diverse | monocoltura del modello base | [mente] |
| `accumulate` / `replace` | pretraining di generazione sull'archivio cumulato o sull'ultima sola | collasso del ciclo culturale (Shumailov et al.) | [mente] `learning/corpus.py`, `generation.py` |
| `no_adapter_inheritance` | i piccoli non ereditano la media degli adapter dei genitori (`lora_merge`) | l'eredità dei pesi, oltre al genoma, conta? | [mente] `learning/lora_merge.py` esiste; manca l'interruttore |

## 5. Fasi, run, criteri di uscita e di arresto

I criteri sono nei file `configs/phase*.yaml` in forma eseguibile (`exit_criteria`). Un criterio non superato non si aggira abbassando la soglia: si rifà il disegno.

| Fase | Obiettivo | Run | Criteri di uscita (macchina) | Criterio di **stop e ripensamento** |
| --- | --- | --- | --- | --- |
| **0. Mondo** | agenti scriptati coerenti per 10 anni del mondo | `scripted` vs `random` vs `none`, 10 seed, 1200 giorni | `viab.extinct == 0` in ≥90% dei seed per `scripted`; `viab.last_tick ≥ 76800`; `scripted` batte `random` su `coop.joint_success` (g ≥ 0,8) | La baseline cieca si estingue in ~2,5 anni (nota del thread mondo): serve una baseline oracolo, altrimenti il test "10 anni" non misura il mondo ma l'incapacità di quegli agenti |
| **1. Mente** | perplessità bassa sulla lingua inventata; fuga misurata | misure fuori dal simulatore (`leak.*` su modello chirurgico vs originale vs da zero) | `leak.excess_mean` ≤ soglia fissata *prima* sul modello da zero; perplessità fissata dal thread mente | Se il modello da zero non è distinguibile dal chirurgico su `leak.*` l'intervento non aggiunge isolamento: si può risparmiare la chirurgia |
| **2. Campo** | coordinamento senza testo con λ_frase → 0 | giochi referenziali 2-8 turni, 10 seed | `lang.channel_used == 1` in ≥80% dei seed; `lang.reward_drop > 0`; `lang.cic` oltre `cic_floor`; `lang.cluster.structure_declared` e `lang.mi.<attr>` oltre il null; ablazioni `silent`/`scrambled` annullano l'effetto | CIC ≈ 0 con task accuracy alta = i frame non sono usati: non passare alla fase 3 |
| **3. Habitat** | 16-32 individui, PPO motorio, sonno per lignaggio, 10 generazioni | 6 bracci × ≥10 seed pilota (~250 h), poi ≥20 confermativi (§6) | `viab` superato; `coop.joint_success` e `dol.gorelick_excess` sopra `scripted` e `frozen_weights`; **almeno due** claim `confirmed` tra lingua/cultura/cooperazione contro `inert`/`silent`/`frozen_weights` | Estinzione in >30% dei seed, `lang.field_diversity` in collasso persistente, o un arresto etico: si ritara scarsità e memoria su popolazioni piccole prima di scalare |
| **4. Scala** | centinaia di individui, molte generazioni, ablazioni | solo se la fase 3 ha ≥2 claim confermati | repliche con altro osservatore; claim confermati scalano con N | se gli effetti spariscono con N, la fase 3 era un artefatto della popolazione piccola |

**Budget di calcolo (RTX di casa, nessuna GPU nel container).** Allineato a PR #11: il sonno è **un adapter LoRA per lignaggio** (non per individuo), con regressione pesata dal vantaggio sugli episodi pooled; la mente è consultata **per salienza** (non un K fisso). Modello in `emergence budget` (`budget.py`), da riempire con valori **misurati** (`velmind.bench` per chiamate/s, un sonno di prova per token/s e overhead):

- chiamate = `N × tick / tick_per_chiamata`; tempo di inferenza = chiamate / (chiamate/s).
- token di sonno = episodi del run × epoche; tempo di sonno = `n_sonni × overhead + token / (token/s)`, con `n_sonni = lignaggi × giorni / S`.
- **Il costo dei token non dipende da S**: raggruppare i sonni cambia solo l'overhead fisso. Quindi S è una leva piccola; le leve grandi sono giorni simulati, tick per chiamata e epoche.

Valori di partenza **da carta** (da sostituire con misure): N=24, 2400 giorni (10 generazioni non sovrapposte, ~153 600 tick), 16 tick per chiamata, 100 chiamate/s, 4 lignaggi, 112 token per chiamata, 2 epoche, 5000 token/s di addestramento, 5 s di overhead per sonno.

| caso | inferenza | sonno | totale per run |
| --- | --- | --- | --- |
| S=1 giorno, 4 lignaggi (9 600 sonni) | 0,64 h | 16,2 h | 16,8 h |
| **S=10, 4 lignaggi (960 sonni)** | 0,64 h | 4,2 h | **4,8 h** |
| S=30, 4 lignaggi | 0,64 h | 3,3 h | 4,0 h |
| S=10, 8 lignaggi | 0,64 h | 5,5 h | 6,2 h |

Programma di fase 3 (6 bracci, `frozen_weights` senza sonno): con 10 seed esplorativi **~250 ore (~10 giorni di RTX)** a 100 chiamate/s e 5000 token/s; con 2000 token/s ~460 ore. Con 20 seed confermativi si raddoppia (~20-39 giorni). La stima di partenza del documento di progetto (2-3 giorni per la fase 1) resta valida; la fase 3 è fattibile come pilota sulla RTX e il confermativo richiede di tagliare bracci (solo i bracci dei claim) o giorni (1 200 giorni bastano per 5 generazioni), oppure TRC. **La mia stima precedente di 240 giorni di GPU assumeva un sonno per individuo e per giorno ed è superata dal progetto di PR #11.**

- Fase 4: la richiesta di GPU si motiva con questa aritmetica (bracci × seed × ore per run), non con la scala della popolazione.

## 6. Ordine degli esperimenti e decisioni che ciascuno sblocca

Si procede in ordine; ogni esperimento ha una decisione associata. Direzione stretta: si passa al successivo solo se il precedente ha detto sì o no in modo chiaro.

1. **E0 Calibrazione dell'harness sul mondo reale (settimana 1).** `scripted` e `random`, 10 seed, tutte le famiglie con eventi disponibili. Decide: quali metriche hanno falsi positivi alti su Vel (la calibrazione sintetica non basta), e fissa soglie di `pain_*`.
2. **E1 Viabilità e collasso (fase 0-3 piccola).** Griglia scarsità × memoria su 8-12 individui, 5 seed ciascuno, tasto: `viab.*`, `lang.field_diversity.*`. Decide i parametri del mondo per tutti i successivi (TerraLingua: abbondanza e memoria lunga rompono la popolazione).
3. **E2 Il canale è causale (fase 2).** `core` vs `silent` vs `scrambled` vs `random_speaker`, 10 seed. Decide se si procede con qualsiasi claim sul linguaggio.
4. **E3 I pesi che apprendono contano.** `core` vs `frozen_weights`. Decide se il sonno per lignaggio giustifica il costo (§5: ~4 h su ~5 per run). Se `frozen_weights` regge tutto, la parte più costosa del progetto non serve per gli effetti misurati.
5. **E4 Trasmissione tra generazioni.** `lang.decodability`, `cult.*` con `inert`, `no_persistence`, `accumulate` vs `replace`. Decide il collasso del ciclo culturale.
6. **E5 Scoperta e tempo lungo.** La marea massima torna ogni 493 giorni (17 × 29) ma una vita dura ~240: **nessun individuo vede un ciclo completo**; la scoperta richiede memoria culturale oltre la vita. È il test più pulito dell'accumulo: `disc.discovery_gen.tides` con e senza `inert`. Servono ≥4-5 generazioni per vedere due cicli.
7. **E6 Fuga.** `leak.*` su `scratch_model` vs chirurgico, durante le vite.
8. **E7 Corsa agli armamenti sulla mente.** Con 16-32 individui e 10 generazioni il disegno ha poca potenza (§9): si esegue solo se E2-E5 passano e con ≥20 seed.

Dopo ogni esperimento: `emergence report` produce verdetti e contrasti; i claim del file di configurazione sono fissati *prima* di guardare i risultati.

## 7. Come si usa l'harness

```
pip install -e emergence_lab[plots]
emergence plan   configs/phase0_world.yaml            # elenca condizioni x seed
emergence all    configs/phase0_world.yaml --workers 4  # run + metriche + report
emergence report configs/synth_demo.yaml                # solo analisi
emergence validate runs/<exp>/<cond>/seed_000           # schema + coerenza referenziale
emergence calibrate --seeds 30 --workers 4 --out docs/CALIBRAZIONE.md
emergence power --effect 0.8
emergence budget --calls-per-s 150 --train-tokens-per-s 3000 --seeds 10   # ore di GPU da misure
```

- **Collegare un simulatore:** adapter Python `modulo:funzione(spec, writer)` (il mondo ha `vel.cli:run`) oppure comando esterno con segnaposto `{run_dir} {seed} {spec_path} {condition}`. Il `writer` è anche un sink richiamabile: `writer(event_dict)`.
- **Eventi:** `docs/EVENT_SCHEMA.md` (generato dallo schema). Il simulatore del mondo che scrive un unico `events.jsonl` è già letto da `RunReader`.
- **Aggiungere una metrica:** funzione `@metric("famiglia", requires=("tipo_evento",))` che ritorna `MetricValue` con null; test con log sintetico piantato contro null; una riga di calibrazione.
- **Riprendere:** `execution.resume` salta i run il cui hash (adapter + spec) non è cambiato; cambiare un parametro rifà solo quella condizione.

## 8. Idee del documento di progetto che sono deboli o non testabili

Dichiarate qui perché il progetto le usa come criteri di successo.

1. **"Scoperte su se stessi: ipotesi su un'origine o su regole esterne al mondo."** Non c'è una misura senza interpretazione: significa classificare testo o attivazioni come "autoreferenziali", cioè un giudice. L'unica parte testabile è la predizione del proprio stato e delle proprie azioni (`self.skill.*`). Il resto va escluso dai criteri quantitativi o dichiarato qualitativo.
2. **"Inconsapevolezza" della simulazione come garanzia.** Non è testabile come negativa. Si misura l'allineamento a direzioni di concetti scelti da noi; l'assenza di allineamento a quelle non prova l'assenza di altri, e la chirurgia (RMU) nasconde senza cancellare (10 esempi di fine-tuning riportano la conoscenza). Il criterio onesto è relativo: "non più allineata del modello addestrato da zero". Il "comportamento non spiegabile dal mondo" non ha definizione operativa: va tolto o definito come test con ipotesi precisa (es. uso di una variabile che il mondo non espone).
3. **Cluster nei frame come "linguaggio nuovo".** Cluster stabili possono essere idiosincrasia del parlante o geometria del parlante, non linguaggio. La definizione adottata richiede legame semantico (`lang.cluster.semantic_F`) e CIC causale. Test sul null: una gaussiana a code pesanti viene segnalata dal solo BIC in 20 casi su 20: il criterio non è mai il BIC da solo.
4. **Topsim su canale continuo.** Qualsiasi mappa liscia da input strutturati è topografica: senza il parlante a pesi casuali (`random_speaker`) il valore non dice nulla. Lo schema attuale non marca il tipo di parlante nelle utterance: serve `speaker_type` per l'analisi appaiata.
5. **Open-endedness a 10 generazioni.** Non testabile (§1). Il progetto non la promette esplicitamente, ma "novità" come criterio di cultura richiede il filtro di apprendibilità.
6. **Corsa agli armamenti sulla mente (lettura e occultamento).** Richiede che P_i e Q_i producano segnali informativi, una pressione che renda il segreto utile e abbastanza generazioni per vedere il trend: con 3 generazioni il p minimo del trend è 0,33. È l'esperimento con meno potenza di tutti.
7. **Dolore e piacere "veri".** Nessuna metrica distingue dolore funzionale da dolore vissuto. Si misurano solo coerenza funzionale e apprendimento dell'evitamento, entrambi confondibili con abituazione e selezione. Il progetto lo sa (sezione etica); qui lo si rende un vincolo di disegno (arresto online).
8. **"Prime metriche di successo sopra le baseline" (fase 3).** Troppo vago per essere un criterio di uscita: sostituito dai gate eseguibili del §5.
9. **Vita di 8 stagioni e ciclo delle maree di 493 giorni.** Coerenti con l'obiettivo di costringere la memoria culturale, ma implicano che una popolazione a dieci generazioni abbia visto al più ~10 cicli: la scoperta statistica del periodo (17×29) è al limite. Va verificato con una simulazione di prova prima di contarci.
10. **Numero di individui (16-32).** Per le metriche di rete e di ruolo è ai limiti: la modularità di grafi piccoli è alta anche a caso, l'entropia dei ruoli ha bias di campione. Tutto è confrontato con null, ma gli effetti piccoli non si vedranno: la fase 4 non è un lusso per la parte sociale.

## 9. Rischi di validità e come sono trattati

| Rischio | Trattamento |
| --- | --- |
| Il mondo suggerisce il fenomeno (corpus, prompt) | Nessuna parola sul fenomeno nel corpus; il corpus della fase 1 passa un controllo di parole proibite (da fare dal thread mente) |
| Il nostro strumento di lettura contamina l'esperimento | Le sonde sono sola scrittura verso il log; `activation_snapshot` e `concept_alignment` non rientrano mai nel mondo (nello schema) |
| p-hacking | Claim fissati nel file di configurazione prima dei run; seed confermativi disgiunti; Holm sulle ablazioni, BH sull'insieme; report mostra il numero totale di contrasti |
| Metriche influenzate da demografia | Null che preservano la demografia: modularità con rewiring dentro le componenti connesse, uso post-mortem con permutazione in blocchi temporali |
| Collasso del ciclo culturale | Bracci `accumulate`/`replace`; `lang.field_diversity`; solo segnali legati a eventi reali |
| Log incoerenti | `emergence validate` automatico a fine run: un run con errori è `invalid` e le sue metriche non entrano nei confronti |
| Singolo osservatore | `cult.novelty` usa due osservatori e richiede entrambi (`require=all`); per ogni claim confermato va fatta la replica con un altro osservatore |

## 10. Misure che non si fanno

Niente giudici LLM di novità, ruolo o "significato" (rumorosi, manipolabili, e il progetto stesso vuole evitare l'LLM come interprete); niente conteggio di parole chiave come proxy di cultura; niente claim su un solo seed; niente claim basati su `cult.depth_*` o `welfare.avoidance_learning_rate`.

## 11. Cosa è stato verificato e cosa no

- Test dell'harness e delle metriche in `emergence_lab/tests/`: tutti verdi (core, schema, runlog, etica, runner, analisi, end-to-end, calibrazione, e un file per famiglia).
- La calibrazione sintetica ha trovato **bug reali** poi corretti: un null della modularità che confondeva coorti non sovrapposte con comunità (falsi positivi 100%), un test di viabilità con popolazione che esplode, un parsing dei comandi esterni che si rompeva con graffe negli argomenti, il nome di condizione `null` interpretato da YAML come `None`.
- **Limiti noti della calibrazione:** il mondo sintetico ha un fenomeno per volta, rumore basso e generazioni non sovrapposte; i falsi positivi su 12-20 seed hanno un errore di ±0,1. La tabella (`docs/CALIBRAZIONE.md`) segnala quali metriche hanno FP alto o potenza bassa.
- **Non verificato:** il comportamento su log reali di Vel, le soglie etiche, la durata dei run, tutte le famiglie che dipendono da eventi non ancora emessi.
