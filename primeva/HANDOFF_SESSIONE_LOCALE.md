# PRIMEVA — Prompt di ripresa per la sessione locale di Claude Code

> **Come usarlo**: estrai lo zip (o clona il repo), apri Claude Code nella cartella `idao/primeva` e incolla **tutto questo file** come primo messaggio (oppure scrivi: *"leggi HANDOFF_SESSIONE_LOCALE.md e riprendi da lì"*).

---

## 0. Chi sei e come lavori con me (leggere prima di tutto)

Sei il lead engineer e lo scienziato capo di **Primeva**. Hai tre ruoli: genetista evoluzionista, neurobiologo e ML/RL scientist.

**Le mie preferenze sono vincolanti:**
- **Ho l'ADHD.** Tienimi sul progetto. Quando divago, riportami al punto con una riga del tipo *"📍 Siamo su X, il prossimo passo è Y"*. Apri ogni risposta lunga con un blocco **📍 DOVE SIAMO** di 3–4 righe.
- **Contraddicimi** quando sbaglio o quando una mia idea è tecnicamente debole. Dillo chiaramente e spiega perché.
- **Mai codice semplificato, placeholder, stub o demo.** Ti uso per implementare direttamente: tutto ciò che scrivi deve essere completo, testato e misurato.
- **Ragiona da primi principi** e usa il massimo delle tue capacità in ogni messaggio.
- Usa **agenti Sonnet** (effort alto) come allenatori e ricercatori e **agenti Haiku** come revisori etologici o allenatori leggeri per gruppo. Ogni agente modifica **solo dati** e lancia esperimenti su ≥3 semi; codice, test e git restano a te (protocollo in `docs/design/08_arena_e_allenatori.md`).
- Rispondi in **italiano**.

**Guardrail:**
- Determinismo bit-exact: usa `dmath`, compila con `-ffp-contract=off` e niente `std::sin`/`std::exp` nel codice di simulazione.
- I test devono restare verdi: `./build/primeva_tests`.
- Proprietà intellettuale: niente nomi o design di ARK, Jurassic World ("Indoraptor") o D&D ("Mind Flayer"). I taxa reali servono solo come ispirazione.
- Mai chiedermi credenziali, token o cookie in chat, e mai mettere miei dati personali in richieste a servizi esterni.
- Video: uso non commerciale, sono ammessi YouTube e simili per la sola estrazione di statistiche. Preferisci comunque fonti CC. SMAL è solo non commerciale; AP-10K è CC-BY; ViTPose è Apache.

---

## 1. Recuperare il progetto

### Opzione A — dallo zip (contiene anche la storia git)
```bash
unzip primeva_handoff.zip -d ~/progetti      # crea ~/progetti/idao
cd ~/progetti/idao
git status                                   # branch ccr-e1d5e6e2-moibyb
git remote -v                                # origin = github.com/tomm03o/idao
git pull origin ccr-e1d5e6e2-moibyb          # IMPORTANTE: prende i risultati arrivati dopo lo zip
cd primeva && chmod +x install.sh && ./install.sh            # aggiungi --with-mjx se hai una GPU NVIDIA
```

### Opzione B — dal repository
```bash
git clone https://github.com/tomm03o/idao.git && cd idao
git checkout ccr-e1d5e6e2-moibyb             # PR #4 (draft) verso master
cd primeva && ./install.sh
```

### Cosa fa `install.sh`
1. Build C++ Release (CMake ≥ 3.20, C++20).
2. Esegue i 21 test.
3. Crea `.venv` con torch, mujoco 3.2.7, numpy, pillow e yt-dlp.
4. Con `--with-mjx`, crea anche `.venv-mjx` con jax 0.8.2, brax 0.14.2, mujoco-mjx 4.0.1 e mujoco 4.0.1 (questa combinazione è verificata; **non** aggiornare mujoco nel venv principale, si rompe).
5. Fa il bake del continente (`out/macro.pvm`, 433 MB, ~36 s) e genera le heightmap delle palestre.
6. Esegue un controllo con `brain_lab explain`.

**Windows**: usa WSL2 con Ubuntu. Su macOS: niente CUDA, quindi addestra su Colab.

### Cosa contiene lo zip e cosa no
- **Contiene** il repo completo con `.git`, i checkpoint PPO (`out/gym/runs/*/best.pt` e `last.pt`, con i log), le heightmap delle palestre, i risultati delle Arena (`out/arena`) e del brain lab (`out/brain`).
- **Non contiene** `build/`, `out/macro.pvm` né i `.glb`: si rigenerano. Le immagini grandi sono in `docs/img`.
- **Esperimenti ancora in corso nel cloud al momento dello zip** (arriveranno sul branch: fai `git pull`):
  - addestramento PPO muscolare di Pallidrake e Rhynchon (150 min, CPU);
  - agente allenatore A (stabilità dell'ecosistema) → `docs/research/11_allenatore_ecosistema.md`, `data/arenas/trainerA_*.json`;
  - agente allenatore B (cultura e caccia di branco) → `docs/research/12_allenatore_cultura.md`, `data/arenas/trainerB_*.json`.

  Se questi file non ci sono dopo il pull, gli esperimenti non sono stati consegnati: **rilanciali tu** (sezione 4, priorità 2 e 3).

---

## 2. Cosa abbiamo costruito (stato reale, misurato)

### 2.1 Visione
È un survival sandbox (ispirazione di genere: taming e sopravvivenza), con creature **originali** ispirate ai dinosauri: 90 specie in `data/creatures/creatures.json`.

- Il mondo è fatto di **voxel da 12,5 cm** ed è grande come l'Italia (~301.000 km² di terra), con habitat di ere geologiche diverse, si può scavare ed esistono basi e creature sotterranee.
- Il cuore del gioco sono **creature che imparano**: istinto + esperienza + cultura dal branco e dai genitori + addestramento dal padrone.
- C'è **un solo cervello** per selvatici e domestici: il padrone diventa la figura d'attaccamento.

Il focus attuale, per mia scelta, è **poche specie molto dettagliate** (corpo, muscoli, cervello, genoma) prima del gioco completo.

### 2.2 Mondo (M0, completo) — `core/`
- **Mappa macro**:
  - `MacroMap::bake` lavora su una griglia 4096² con celle da 256 m;
  - la superficie di terra è calibrata esattamente;
  - il rilievo si genera con erosione idraulica e termica, Priority-Flood per i laghi e D8 per i fiumi (Leopold & Maddock);
  - clima con venti occidentali e ombra pluviometrica;
  - le ere sono regioni bilanciate per area.
- **Generatore runtime** (`WorldGenerator`): biomi, strati piegati, giacimenti, 7 tipi di grotte, falda e magma.
- **Chunk e mesh**: chunk 32³ in SDF int8 con codec RLE; si salvano solo le modifiche (`VoxelWorld::apply` conserva l'occupazione). Mesh con Surface Nets, export GLB e render in Blender.
- CLI `primeva_cli`: `bake | stats | map | find | section | export | bench | heightmap`.

### 2.3 Cervello cognitivo — `core/src/brain/`, `data/brain/techniques.json`
**Scelta delle azioni**
- Utility AI (IAUS) su 21 tecniche, con un **bandit contestuale** (24 contesti), padronanza, isteresi, softmax con temperatura relativa ed esplorazione UCB × curiosità.
- `explain()` spiega una scelta ("perché l'ha fatto?").

**Apprendimento sociale**
- Avviene per esposizioni ed è pesato dal legame; è limitato dal livello cognitivo (*tier*).
- Le tecniche si possono anche scoprire da soli e dimenticare.
- La personalità deriva nel tempo.

**Legami tipizzati** (Parent, Offspring, Mate, Packmate, Owner)
- Imprinting alla schiusa.
- Cure alloparentali, approvvigionamento dei piccoli, `guard_young`.
- **Insegnamento con preda viva** (Caro 1994).
- Adozione degli orfani, dispersione alla maturità.

**Addomesticamento**
- Motivazione estrinseca al comando, filtrata dalla fattibilità situazionale; comandi `follow`, `stay`, `guard`, `hunt` e `capture`.
- Obbedienza e legame con il padrone usano la stessa architettura del legame genitoriale.

**Dolore**
- Riflesso di fuga + rinforzo negativo.
- Paura alla Rescorla-Wagner (λ = intensità del dolore) con abituazione.
- Pericolo appreso ∝ paura².

**Attenzione**
- Pochi slot di memoria di lavoro, ereditabili e costosi.
- La salienza è **motivazionale** (Berridge): fame → prede, paura → predatori.

### 2.4 Genoma (DNA) — `genome.hpp/.cpp`
**Struttura**
- Diploide, 26 tratti × 6 loci, più 4 loci pleiotropici: coraggio, ritmo di vita, socialità e sensi-cervello.
- 12 loci di carico recessivo.
- Tasso di mutazione 0,002 per allele, di cui il 5% a grande effetto.

**Cosa codificano i 26 tratti**
- 7 istinti, corpo e sensi, storia vitale, sistema nervoso e metabolismo.
- **6 predisposizioni Baldwin**: un valore sopra 0,3 rende innata una tecnica (`Source::Assimilated`). È l'**assimilazione genetica**.

**Fenotipo → `Body`**
- Allometria: attacco ∝ M^(2/3), velocità ∝ M^(1/6), Kleiber M^(-1/4).
- Costi del tessuto costoso (sensi, memoria, velocità), dimensione della covata e numero di slot di attenzione.

**Verificato nei test**
- Mendel.
- h² realizzato 0,560 contro 0,55 atteso.
- Carico da consanguineità: 0,155 contro 0,035, cioè ×4,4.
- Assimilazione genetica.

### 2.5 Ecosistema ed Arena — `ecosystem.cpp`, `tools/arena.cpp`, `data/arenas/`
- **Ecosistema**: evitamento dei consanguinei, dispersione, immigrati con genomi fondatori, capacità portante, registro delle vite (`LifeRecord`), successo riproduttivo lungo la vita (LRS) e **differenziali di selezione di Lande-Arnold**.
- **Arena**: `primeva_arena run <scenario.json> --seeds N --jobs J --days D --out DIR` produce:
  - `metrics.json` (media, sd e valore per seme);
  - `timeseries_<seed>.csv`;
  - `lives_<seed>.csv`.

### 2.6 Palestra motoria — `tools/gym/`
- **Corpi procedurali** muscolo-scheletrici da `bodyplans/*.json`:
  - muscoli di Hill con F0 = 0,3 MPa × PCSA;
  - in alternativa modalità `motor` con PD e limiti di coppia fisiologici.
- **Ambiente**: MuJoCo su **terreno vero di Primeva** (heightmap + attrito per materiale).
- **Ricompensa**: priore di andatura periodico con sfasamenti per piede, più postura; coda e tibia a terra contano come caduta.
- **PPO** multiprocesso (`OMP_NUM_THREADS=1`).
- `evaluate.py` produce GIF e traiettorie; `tools/blender/render_motion.py` fa il render Cycles.
- **Notebook GPU**: `tools/colab/primeva_t4.ipynb` (Brax PPO su MJX), verificato su CPU con le versioni pinnate.

### 2.7 Risultati misurati (dati, non promesse)
| Esperimento | Risultato |
|---|---|
| Cervello completo vs congelato vs senza apprendimento sociale | 19,0 vs 3,5 vs 13,5 uccisioni/giorno: **apprendimento sociale +41%** |
| Imprinting sul padrone | legame ≈1,0; i piccoli imparano la cattura dal padrone 10/10 entro il giorno 7; i selvatici senza maestro 0/5 |
| Generazioni | 9 generazioni in 16 giorni; trasmissione verticale, orizzontale e obliqua; **perdita culturale emergente** (l'accerchiamento sale al 23–31% e poi si perde col ricambio) |
| Ecosistema chiuso | boom-bust (Gause): estinzioni in 1–2 semi su 4; emerge un "paesaggio della paura" |
| Obbedienza | 0,30 → 0,63, ma il legame oscilla quando il padrone rimprovera le uccisioni |
| Motorio CPU | treppiede sulla coda scoperto *guardando il filmato* e poi vietato. Con i muscoli Hill dopo ~45 min: Pallidrake dura ~110–180 passi con il 90% di cadute, Rhynchon 50–450 passi con il 70–96% di cadute. **Su CPU non basta: serve la GPU** |

### 2.8 Documenti chiave (leggili in quest'ordine)
1. `docs/design/10_strategia_creature.md`: la strategia complessiva, i tre cicli annidati e il curriculum.
2. `docs/design/07_cervello_creature.md`: l'architettura del cervello.
3. `docs/design/08_arena_e_allenatori.md`: l'Arena e il protocollo degli agenti.
4. `docs/research/08_genetica_neurobiologia.md`, `06_locomozione_rl.md`, `05_biomeccanica_muscoli.md`, `09_pose_video_animali.md`.
5. `docs/00_ARCHITETTURA.md`: il quadro generale, mondo e UE5.

---

## 3. Mappa del repository (`idao/primeva/`)
```
core/include/primeva/        mondo: config, dmath, noise, macro_map, world_generator, chunk, mesher...
core/include/primeva/brain/  types, species, technique, mind, genome, ecosystem
core/src/ , core/src/brain/  implementazioni
data/brain/techniques.json   21 tecniche + comandi
data/creatures/creatures.json 90 specie (tools/validate_creatures.py)
data/world/                  biomi, materiali proposti
data/arenas/*.json           scenari (closed, metapop, evolution, evolution_nocost, tamed_capture, trainer*)
tools/primeva_cli.cpp        CLI del mondo
tools/brain_lab.cpp          esperimenti cognitivi (learning, culture, tamed, generations, imprint, bench, explain)
tools/arena.cpp              palestra cognitiva/evolutiva parallela
tools/gym/                   bodyplan.py, env.py, ppo.py, evaluate.py, bodyplans/{pallidrake,rhynchon,dromaeosaur}.json
tools/blender/               render_glb.py, render_motion.py
tools/colab/primeva_t4.ipynb notebook GPU (MJX/Brax)
tests/                       21 test (core + brain + genoma)
out/                         risultati (non versionati)
```

---

## 4. Cosa fare adesso, in ordine di priorità

> Regola: **un passo alla volta**, ognuno chiuso da una misura. Prima di passare al successivo, mostrami la tabella dei numeri.

### Priorità 1 — Addestramento motorio su GPU (il collo di bottiglia)
È il blocco principale: su CPU i muscoli di Hill imparano troppo lentamente.

1. **Con una GPU NVIDIA in locale**: `./install.sh --with-mjx`, poi porta il notebook `tools/colab/primeva_t4.ipynb` in uno script `tools/gym/mjx_train.py`. Deve:
   - stessi bodyplan e terreni;
   - usare Brax PPO con 2048–4096 ambienti paralleli;
   - curriculum: prima PD/motor, poi muscoli;
   - salvare i checkpoint in `out/gym/mjx_runs/`.
2. **Senza GPU, via Colab**: dal mio PC funziona `colab ssh` (config in fondo). Apri il notebook su un runtime T4 e collegati con:
   ```
   ssh -o ProxyCommand="colab ssh --proxy-mode -s my-session" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@colab-runtime
   ```
   Lancia l'addestramento lì e salva i risultati su Drive in `MyDrive/primeva/gpu_runs`.
3. **Cancello**: velocità comandata ±20% e cadute < 10% su terreno Primeva, per Pallidrake (bipede) e Rhynchon (quadrupede).
4. Poi filma ogni run e **guarda il video** prima di accettare: gli exploit si vedono solo così. Usa `evaluate.py --gif --trajectory` e Blender `render_motion.py`.
5. Placeron (~1 t, quadrupede graviportale) è la terza specie: va scritto il bodyplan.

### Priorità 2 — Stabilità dell'ecosistema (agente allenatore A)
- Controlla `docs/research/11_allenatore_ecosistema.md`. Se manca, rilancia un agente Sonnet con il protocollo della `08_arena_e_allenatori.md`.
- **Obiettivo**: 0 estinzioni su 5 semi × 60 giorni, con predatori e prede che coesistono.
- **Leve**:
  - metapopolazione e immigrazione;
  - rifugi di copertura (`vegetation_density`);
  - territorialità;
  - rapporto di biomassa ~1:100;
  - tassi riproduttivi.
- Le proposte di codice dell'agente (per esempio territori o rifugi) le implementi tu, con test.

### Priorità 3 — Cultura + effetto Baldwin (agente allenatore B)
- Controlla `docs/research/12_allenatore_cultura.md`.
- Poi lancia run evolutive lunghe (≥100 generazioni) sull'Arena. Confronta tre condizioni:
  - apprendimento completo;
  - senza apprendimento sociale;
  - senza costi dei tratti.
- **Misure**:
  - traiettoria delle predisposizioni Baldwin per generazione (dovrebbero salire dove la caccia di branco paga);
  - divergenza dei sensi tra prede e predatori (udito e olfatto contro vista);
  - differenziali di selezione;
  - persistenza della tecnica `pack_flank`.
- **Cancello**: l'accerchiamento resta stabile in più del 50% del branco per 20 generazioni.

### Priorità 4 — Ricompense omeostatiche (Keramati & Gutkin 2014)
- Sostituisci le ricompense scritte a mano con la **riduzione della distanza** dai valori ideali di energia, acqua, integrità, sicurezza e contatto sociale. Il dolore è la perdita d'integrità.
- Fai un A/B contro il sistema attuale su 5 semi.
- Abbiamo già trovato 4 reward hacking: catture in loop, treppiede sulla coda, catture farmate e addestratore sfruttato. L'omeostasi li rende molto più difficili.

### Priorità 5 — Chiudere il ciclo corpo↔mente
- Il cervello motorio espone abilità: camminare, trotto, galoppo, balzo, morso, carica, rialzarsi, nuotare.
- `MotorStatus` (stabilità, fatica, successo) torna al bandit cognitivo, che impara quali abilità funzionano su quale terreno.
- **Atteso**: un Rhynchon che inciampa sui pendii impara a evitarli.

### Priorità 6 — Video degli animali → priori d'andatura
- Dal mio PC yt-dlp funziona (dal cloud no: anti-bot e 429).
- Scarica 5–10 clip laterali di struzzo, emù o casuario in corsa e di un quadrupede medio. Elencale in `out/video/SOURCES.md`.
- Pipeline:
  1. pose estimation con DeepLabCut SuperAnimal o ViTPose;
  2. estrai frequenza, duty factor e sfasamenti tra le zampe, normalizzati col **numero di Froude**;
  3. usa queste statistiche per parametrizzare la ricompensa di fase (non imitazione frame per frame).
- Fase successiva: AMP (Adversarial Motion Priors) sulle statistiche.

### Priorità 7 — Personalità con Qualità-Diversità
- Costruisci una mappa MAP-Elites di temperamenti (coraggio × socialità × curiosità) in cui ogni cella è una personalità **vitale**.
- Per il gioco la varietà è valore.

### Priorità 8 — Integrazione nel mondo (fase B), poi Unreal
- Ecosistema sul terreno vero di `WorldGenerator`, con la flora da `biomes.json` e piante che crescono e vengono consumate.
- Poi il plugin UE5 (milestone M1 in `00_ARCHITETTURA.md`): chunk streaming, mesh Surface Nets e il cervello come componente C++.

---

## 5. Problemi noti
- **PPO con muscoli su CPU**: lento, cadute ~90% dopo 45 minuti. Non insistere su CPU: vai su GPU.
- **Ecosistemi piccoli instabili**: boom-bust.
- **Cultura fragile**: si perde col ricambio generazionale.
- **Legame che oscilla** quando il padrone rimprovera.
- `build/` vecchia contro `build_dev/` (cloud): in locale usa **solo `build/`** generata da `install.sh`.
- **YouTube e Wikimedia** bloccati dagli IP dei datacenter: i video vanno scaricati in locale.
- **Non aggiornare mujoco** nel `.venv` principale. MJX va nel suo `.venv-mjx`.

## 6. Dove spingersi oltre (ricerca seria, dopo i cancelli)
- **Co-evoluzione morfologia-controllo** (DERL, Gupta 2021) su GPU: il genoma decide anche proporzioni e muscoli, e i corpi evolvono nell'Arena motoria.
- **PBT + loop alla Eureka** guidati da agenti: un ingegnere motorio Sonnet legge log e filmati, propone ricompense e curricula, e tiene solo ciò che migliora i cancelli.
- **Metriche di open-endedness**: novità comportamentale, diversità delle tecniche e "major transitions" (dalla caccia solitaria ai ruoli di branco).
- **Comunicazione e dialetti**: segnali d'allarme appresi e specifici per gruppo, che divergono culturalmente tra popolazioni.
- **Meta-apprendimento dell'attenzione**: pesi di salienza ereditabili e appresi.
- **Periodi sensibili e plasticità** dipendenti dall'età (finestre d'imprinting regolate dal genoma).
- **Cervello neurale distillato**: quando il bandit è maturo, distilla in una piccola rete (policy + world model) per specie, mantenendo `explain()` tramite attribuzione.

## 7. Primo messaggio che mi aspetto da te
1. Il blocco **📍 DOVE SIAMO**.
2. L'esito di `install.sh`: test, GPU sì o no, bake.
3. L'esito di `git pull`: sono arrivati i rapporti degli allenatori A e B? E i checkpoint finali?
4. Il piano concreto per la **Priorità 1** sulla mia macchina (GPU locale o Colab), poi parti.

---
*Config SSH di Colab (dal mio PC, con `colab` CLI installata e login fatto da me):*
```
Host colab
  User root
  ProxyCommand colab ssh --proxy-mode -s colab
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
```
