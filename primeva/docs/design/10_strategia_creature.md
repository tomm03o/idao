# Strategia: creare creature che evolvono, imparano e si legano

> **📍 DOVE SIAMO**
> - Tre specie focali con corpi muscolo-scheletrici in addestramento: Pallidrake, Rhynchon, (Placeron in coda).
> - Cervello unico per selvatici e domestici; legami, imprinting, genoma diploide, dolore, attenzione.
> - Palestra cognitiva ed evolutiva (**Arena**), palestra motoria (CPU), notebook GPU per Colab T4 verificato.
> - ⏭️ Il prossimo passo dipende da te: eseguire il notebook sulla T4 (sezione 6). Io intanto porto avanti il bilanciamento e le generazioni con gli agenti allenatori.

Questo documento sintetizza tutto ciò che hai chiesto in questa conversazione e la strategia per ottenerlo. Ogni punto cita cosa abbiamo **già misurato** e cosa resta da fare.

---

## 1. L'obiettivo, riformulato da primi principi

Non vogliamo "animazioni intelligenti". Vogliamo **popolazioni di animali** in cui:
1. il **corpo** (ossa, muscoli, sensi) è fisicamente plausibile e impara a muoversi;
2. il **cervello** impara nella vita: dall'esperienza, dai genitori, dal branco, dal padrone;
3. la **specie** evolve tra generazioni: istinti, sensi, taglia, ritmi di vita;
4. tutto questo produce **comportamenti emergenti** leggibili e personalità uniche, stabili in un ecosistema.

Sono **tre cicli di adattamento annidati**, con scale temporali diverse. La strategia è farli girare insieme, ciascuno con lo strumento giusto:

| Ciclo | Scala temporale | Cosa cambia | Strumento | Dove gira |
|---|---|---|---|---|
| Evoluzione | generazioni (giorni di gioco) | genoma: istinti, sensi, taglia, sviluppo, propensioni | selezione naturale nell'Arena (fitness = successo riproduttivo) | CPU, qui |
| Sviluppo | vita giovanile | imprinting, legami, crescita del corpo, periodi sensibili | ontogenesi nell'ecosistema | CPU, qui |
| Apprendimento | minuti di gioco | valori Q, padronanza, tecniche, paure e appetiti | bandit, osservazione sociale, condizionamento | CPU, qui (e in gioco) |
| Controllo motorio | addestramento offline | come muovere ossa e muscoli | RL (PPO) con priori di andatura | GPU (T4) + CPU |

## 2. Strategie innovative (serie, con base scientifica)

### 2.1 Effetto Baldwin: ciò che si impara diventa istinto
Hinton & Nowlan (1987); Gupta et al. (2021, DERL, verificato in `research/08`).
- **Idea**: aggiungere al genoma delle *predisposizioni ereditabili per categoria di tecnica*, cioè la padronanza iniziale e il tasso di apprendimento per caccia di gruppo, agguato, difesa e così via. Se in una popolazione la caccia di gruppo dà fitness, la selezione favorisce gli individui che la imparano più in fretta. In poche decine di generazioni l'apprendimento si "assimila" in istinto (Waddington).
- **Perché conta**: risolve la fragilità culturale che abbiamo *misurato* (l'accerchiamento arriva al 23–31% della popolazione e poi si perde col ricambio generazionale). La cultura apre la strada e i geni la consolidano.
- **Misura**: traiettoria della predisposizione media per generazione; confronto con un controllo senza apprendimento.

### 2.2 Ricompense omeostatiche invece di ricompense scritte a mano
Keramati & Gutkin 2014.
- **Idea**: la ricompensa intrinseca di ogni episodio è la *riduzione della distanza* dai valori ideali di energia, acqua, integrità dei tessuti, sicurezza e contatto sociale. Il dolore è la perdita d'integrità.
- **Perché conta**: abbiamo trovato **4 reward hacking reali** (catture in loop, treppiede sulla coda, catture "farmate", addestratore sfruttato), tutti nati da ricompense scritte a mano. Le ricompense omeostatiche sono molto più difficili da imbrogliare, perché coincidono con la fisiologia.

### 2.3 Curriculum ecologico, "dal nido alla natura"
Comportamenti sempre più complessi, ognuno con un cancello misurato nell'Arena prima di passare al successivo:

| Stadio | Comportamento | Cancello |
|---|---|---|
| 1 | Locomozione (palestra motoria) | velocità comandata ±20%, cadute < 10% su terreno Primeva |
| 2 | Pascolo, acqua, fuga, paura appresa | sopravvivenza adulta > 90% senza predatori, evitamento appreso |
| 3 | Caccia individuale (agguato, inseguimento, scelta della preda) | successo > 15% |
| 4 | Caccia di branco con ruoli | accerchiamento stabile > 50% del branco per 20 generazioni |
| 5 | Cure parentali, insegnamento con preda viva, cultura | sopravvivenza giovanile, trasmissione verticale |
| 6 | Addomesticamento: padrone-genitore, comandi, obbedienza | obbedienza > 0,7 senza crollo del legame |

L'insegnamento con preda viva (già implementato: il genitore immobilizza la preda davanti ai piccoli, come i ghepardi) è un **curriculum "scaffolded" naturale**.

### 2.4 Qualità-Diversità per personalità uniche ma tutte vitali
Mouret & Clune 2015, MAP-Elites.
- **Idea**: non cercare il "Pallidrake ottimo", ma una mappa di temperamenti (coraggio × socialità × curiosità) in cui ogni cella è una personalità *vitale*.
- **Perché conta**: per il gioco la varietà è valore. Le personalità restano uniche per genoma, sviluppo ed esperienza, e la selezione naturale non le appiattisce verso un unico ottimo (selezione dipendente dalla frequenza).

### 2.5 Cervelli che catturano solo l'informazione utile
- **Già fatto**: la memoria di lavoro è limitata a pochi "slot" ereditabili e costosi in energia. La salienza è **motivazionale**: un animale affamato vede le prede, uno impaurito vede i predatori.
- **Misurato**: senza modulazione motivazionale i predatori morivano di fame, perché i compagni di branco riempivano l'attenzione.
- **Prossimo**: imparare i pesi di salienza (meta-apprendimento dell'attenzione) e lasciare che i sensi evolvano per nicchia. Ci aspettiamo che le prede investano in udito e olfatto e i predatori in vista; è misurabile come divergenza dei tratti.

### 2.6 Agenti allenatori: Population-Based Training guidato da LLM
Jaderberg 2017 (PBT); Ma et al. 2023 (Eureka).
- **Allenatori** (Sonnet, effort alto): uno per specie o per domanda scientifica. Modificano **solo dati** (scenari, tecniche, pesi di ricompensa, curricula), lanciano l'Arena su ≥3 semi, accettano un cambiamento solo con effetto misurabile.
- **Revisore etologico** (Haiku): controlla plausibilità e reward hacking su metriche, filmati e `explain`.
- **Ingegnere motorio** (Sonnet): legge i log PPO e i filmati, propone ricompense e curricula motori (stile Eureka).

### 2.7 Due cervelli, un ciclo chiuso
Il cervello motorio espone **abilità** (camminare, trotto, galoppo, balzo, morso, carica, rialzarsi, nuotare), addestrate per specie su GPU. Lo stato motorio (stabilità, fatica, abilità riuscita) torna al cervello cognitivo, che impara *quali abilità funzionano su quale terreno*. Così il corpo influenza la mente: un Rhynchon che inciampa sui pendii impara a evitarli.

### 2.8 Priori di movimento dai video di animali vivi
Da `research/09`.
- Si estraggono **statistiche d'andatura** dagli analoghi viventi (struzzo ed emù per il Pallidrake, quadrupedi per il Rhynchon) normalizzate col numero di Froude: frequenza, duty factor, sfasamenti. Servono a parametrizzare la ricompensa di fase, non a imitare frame per frame: coda e busto dei teropodi non esistono nei viventi.
- **Stato**: YouTube e Wikimedia bloccano gli IP del container (anti-bot e 429). Le clip vanno scaricate dal tuo PC o da Colab; il notebook ha già la pipeline DeepLabCut → statistiche.

## 3. Cosa abbiamo misurato finora (dati, non promesse)

| Esperimento | Risultato |
|---|---|
| Cervello completo vs congelato vs senza apprendimento sociale (12 giorni × 3 semi) | uccisioni/giorno 19,0 vs 3,5 vs 13,5. L'apprendimento sociale vale +41% |
| Imprinting sul padrone | legame ≈1,0. I piccoli imparano dal padrone 10/10 entro il giorno 7; i selvatici senza maestro 0/5 |
| Generazioni (prima del genoma) | 9 generazioni in 16 giorni; trasmissione verticale, orizzontale e obliqua misurate; perdita culturale emergente |
| Genoma | Mendel verificato; regressione genitori-figli = h² (0,560 contro 0,55 atteso); consanguineità ×4,4 di carico espresso |
| Ecosistema chiuso | ciclo boom-bust (Gause 1934): estinzioni in 1–2 semi su 4. Va stabilizzato (sezione 4) |
| Palestra motoria | treppiede sulla coda scoperto *nel filmato* e vietato; postura orizzontale imposta |

## 4. Problemi aperti (onestamente)

1. **Stabilità dell'ecosistema.** I sistemi piccoli collassano. Le leve sono metapopolazione, rifugi di copertura, territorialità, rapporto di biomassa predatore:preda ~1:100 e tassi riproduttivi. → **Agente allenatore A**.
2. **Persistenza della cultura** del branco. → Effetto Baldwin (2.1) e **Agente B**.
3. **Ciclo dell'obbedienza.** Ora si chiude (0,30 → 0,63), ma le uccisioni rimproverate fanno oscillare il legame. → **Agente C**, Fase D del curriculum.
4. **Muscoli Hill con PPO** su CPU: apprendimento lento, come previsto dalla ricerca. → GPU (T4) con MJX; in gioco PD con limiti fisiologici.
5. **Colab e video** richiedono un'azione tua (sezione 6).

## 5. Piano delle prossime iterazioni

1. Agenti allenatori A (ecosistema) e B (cultura e Baldwin) sull'Arena, in parallelo, sui dati.
2. Implementazione delle predisposizioni ereditabili (2.1) e delle ricompense omeostatiche (2.2), confrontate col sistema attuale in Arena (A/B su 5 semi).
3. Run evolutive lunghe (≥100 generazioni) con e senza costi dei tratti, misurando la divergenza dei sensi tra predatori e prede.
4. Su T4: abilità motorie per Pallidrake e Rhynchon, poi le statistiche dai video nella ricompensa di fase.
5. Placeron (1 t) come terza specie motoria.

## 6. Cosa serve da te

- **GPU T4.** Apri `primeva/tools/colab/primeva_t4.ipynb` su Colab con runtime T4 ed esegui le celle. I risultati vanno su Drive in `MyDrive/primeva/gpu_runs`; me li porti caricando lo zip nella chat. In alternativa, collega il tuo computer alla sessione (app desktop Claude con Remote Control o Computer use attivo) e uso io `colab ssh` da lì.
- **Video.** Scarica dal tuo PC 5–10 clip laterali di struzzo, emù o casuario (corsa) e di un quadrupede medio, e mettile in `MyDrive/primeva/video/`.
