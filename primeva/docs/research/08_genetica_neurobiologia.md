# Primeva — Genetica evolutiva, neurobiologia comportamentale e co-evoluzione corpo-controllo

Stato delle fonti: WebSearch disponibile e usato (6 ricerche) per verificare Dochtermann et al., Gupta et al. 2021, Zelenitsky et al., Stevens 2006, Erickson et al. 2004, Aiello & Wheeler 1995. Le citazioni verificate riportano URL reali; tutte le altre sono marcate "(da memoria, da verificare)" e NON hanno URL. I valori numerici di h² e dei parametri sono ordini di grandezza da letteratura, da trattare come priors di design, non come dati.

Fonti verificate via web:
- Dochtermann, Schwab, Sih (2015), Proc. R. Soc. B, meta-analisi h² del comportamento/personalità: https://pubmed.ncbi.nlm.nih.gov/25961374/ è una meta-analisi diversa (Vukasović & Bratko 2015, umani); per Dochtermann 2015 e 2019 vedi https://hal.inrae.fr/hal-03955422v1/file/Dochtermann_etal_JoH_2019.pdf (nota: l'autore corretto è Dochtermann con Schwab e Sih; "Roth, Nakagawa" non risulta).
- Gupta, Savarese, Ganguli, Fei-Fei (2021), Nat. Commun., DERL: https://arxiv.org/abs/2102.02202 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC8494941
- Zelenitsky, Therrien, Kobayashi (2009), Proc. R. Soc. B 276:667: https://pmc.ncbi.nlm.nih.gov/articles/PMC2660930 ; follow-up 2011: https://pmc.ncbi.nlm.nih.gov/articles/PMC3203493
- Stevens (2006), J. Vertebr. Paleontol. 26:321-330: https://complete.bioone.org/journals/journal-of-vertebrate-paleontology/volume-26/issue-2/0272-4634(2006)26[321:BVITD]2.0.CO;2/BINOCULAR-VISION-IN-THEROPOD-DINOSAURS/10.1671/0272-4634(2006)26[321:BVITD]2.0.CO;2.full
- Erickson et al. (2004), Nature 430:772-775 (tirannosauridi): https://dx.doi.org/doi:10.1038/nature02699 ; pagina dell'autore https://www.bio.fsu.edu/~gerick/dinogrowth.htm
- Aiello & Wheeler (1995), Curr. Anthropol. 36:199-221 (expensive tissue): https://web.math.princeton.edu/~sswang/literature_general_unsorted/aiello_wheeler95_curr_anthropol.pdf

Correzione di attribuzione emersa dalla verifica: la meta-analisi sull'ereditabilità della personalità animale è Dochtermann, Schwab & Sih 2015 (Proc B) e, in aggiornamento, Dochtermann et al. 2019 (J Hered). Il lavoro di Vukasović & Bratko 2015 (Psychol Bull) riguarda gli umani (twin ≈ 0.47, famiglia/adozione ≈ 0.22) e non va usato per gli animali.

---

## 0. Sintesi esecutiva

1. Primeva ha già cervello (utility-AI, bandit, mastery, apprendimento sociale, imprinting). Manca il livello "natura": un genoma diploide che specifica (a) priors del cervello e (b) corpo/sensi/storia di vita. La natura non scrive i comportamenti: scrive i parametri dell'apprendimento (tasso, soglie, bias) e i costi/benefici del corpo. Questo è anche ciò che fa la biologia (innato = predisposizione + template, non script).
2. Architettura raccomandata: ~25-30 loci quantitativi diploidi, additivi con piccola dominanza, 1 sola matrice di correlazione genetica sparsa implementata via pleiotropia reale (un locus influenza 2-3 tratti), non via gaussiane correlate. Ricombinazione = assortimento indipendente tra cromosomi + crossover entro cromosoma (6-8 cromosomi).
3. Variazione: in popolazioni piccole (Ne 20-200) la deriva erode h²; contromisure: mutazione per-locus 1e-3 con sigma 0.05-0.1 SD, flusso genico da "migranti" (1 immigrato/generazione), selezione frequency-dependent, ambienti eterogenei, evitamento dell'inbreeding (che è anche biologicamente realistico).
4. Il costo è ciò che rende i tratti non degeneri: cervello (~20x muscolo per grammo di tessuto, ordine di grandezza), occhi, olfatto, taglia, velocità di crescita devono costare energia, tempo di sviluppo o mortalità. Senza costi evolvono super-creature.
5. Dolore = nocicezione (segnale non appreso, soglia ereditabile) + dolore (valenza appresa, modulata da attenzione, stato, contesto). Modello con due canali: riflesso (bypassa il cervello) e affetto (entra nel bandit come reward negativo con scaling).
6. Attenzione: budget limitato A (slot, 3-7) con costo metabolico lineare e costo di switching; è un tratto evolvibile e il principale "limite cognitivo" che crea trade-off.
7. Sviluppo: curva logistica/Gompertz di massa con tasso e massa adulta dai geni; finestre sensibili (imprinting, socializzazione, paura) con durata/plasticità ereditabili; nicchia ontogenetica per i giovani.
8. Fitness: solo riproduttiva (LRS contata come discendenti che raggiungono la maturità), mai punteggi sintetici. Inclusive fitness via relatedness r per i branchi, ma emerge dalla selezione senza essere imposta.
9. Evoluzione corpo-controllo: su CPU è fattibile a livello di tratti parametrici e priors del controller (non morfologie fisiche libere come DERL, che richiede ~migliaia di CPU-core/GPU). Evolvere: taglia, sensi, ritmo di vita, personalità, priors di apprendimento. Fissare: piano corporeo (biped/quadruped), topologia del cervello, repertorio tecniche.
10. Piano sperimentale: baseline senza selezione (deriva pura) vs selezione; misurare h² realizzata, Qst/varianza, correlazioni genetiche, effetto Baldwin, diversità, estinzioni; pitfalls principali elencati in sez. 8.

---

## 1. Architettura genetica per animali simulati

### 1.1 Struttura del genoma

Un genoma è un array di L loci. Ogni locus ha due alleli (diploide), ciascuno un float in [-1, 1] (effetto additivo sul tratto, in unità di SD genetica di fondazione). Struttura dati (C++):

```cpp
struct Locus { float a_mat; float a_pat; };          // alleli materno/paterno
struct Genome {
  std::array<Locus, L> loc;                          // L ~ 48..64
  uint8_t chrom_of[L];                               // cromosoma di appartenenza
  float   cm_pos[L];                                 // posizione in centimorgan (per crossover)
};
struct LocusDef {
  uint8_t id;
  uint8_t n_traits;                                  // pleiotropia (1..3)
  TraitLoad load[3];                                 // {trait_id, peso w}
  float   dominance_h;                               // 0 (additivo) .. 0.3
  float   mut_rate, mut_sigma;
};
```

Valore genotipico di un locus: g_l = (a_mat + a_pat)/2 + h_l * d_l, con d_l = -|a_mat - a_pat| (dominanza direzionale: in eterozigosi l'effetto tende verso l'allele con valore più alto se h>0; formulazione alternativa usuale: g = a_m + a_p + h*(a_m - a_p) segno-dipendente). Scegliere una sola e documentarla; consigliato: modello di Falconer, genotipi aa=-a, Aa=d, AA=+a con d = h·a e h in [0, 0.3].

Fenotipo (tratto k):

z_k = μ_k + σ_G,k · Σ_l w_{l,k} · g_l / sqrt(Σ_l w_{l,k}²) + σ_E,k · e + plasticità

dove e ~ N(0,1) è l'effetto ambientale individuale (sviluppo), σ_G,k la SD genetica di fondazione e σ_E,k fissata da h² = σ_G² / (σ_G² + σ_E²) alla fondazione, cioè σ_E = σ_G · sqrt((1-h²)/h²).

Numero di loci per tratto: 8-20 per tratti poligenici (infinitesimale approssimato), 1-3 loci di grande effetto per pochi tratti discreti (es. polimorfismo cromatico, un allele recessivo letale/deleterio per inbreeding depression).

### 1.2 Ricombinazione

Cromosomi: 6-8 (lunghezza 50-150 cM). Nella meiosi: per ciascun cromosoma si scelgono punti di crossover con processo di Poisson con tasso 1 per 100 cM (interferenza ignorata), si alterna tra i due aplotipi parentali. Cromosomi diversi assortiscono indipendentemente (prob. 0.5). Costo CPU trascurabile (L<100). Questo genera varianza entro-famiglia (segregazione) e rompe il linkage tra tratti correlati, importante: la correlazione genetica da pleiotropia è persistente, quella da linkage disequilibrium decade in poche generazioni (Falconer & Mackay 1996; da memoria, da verificare).

### 1.3 Mutazione

- Tasso per locus per gamete: 1e-3 (molto superiore ai ~1e-8/bp reali, ma ogni "locus" simulato rappresenta un blocco funzionale di molti siti; Lynch ha stimato che l'input mutazionale ai tratti quantitativi dell'ordine di 1e-3 VE per generazione, Houle et al. 1996, da memoria, da verificare).
- Effetto: delta ~ N(0, σ_mut) con σ_mut = 0.05-0.10 (in unità di SD di fondazione dell'allele); una frazione 5% di mutazioni "grandi" con σ=0.5 (code pesanti, distribuzione tipo-gamma di Eyre-Walker & Keightley, da memoria).
- Mutazioni deleterie: 2% dei loci sono "di fitness" con effetto negativo unidirezionale, recessivo parziale (h≈0.1-0.25), selezione contro, per produrre inbreeding depression e carico mutazionale genuini.
- Clamp degli alleli a [-3, +3] per evitare derive illimitate; evitare che il clamp diventi una barriera artificiale (vedi pitfalls).

Mutation-selection balance: per un locus deleterio recessivo con tasso u e coefficiente di selezione s, frequenza di equilibrio q ≈ sqrt(u/s); per parzialmente dominante (h>0) q ≈ u/(h·s). Con u=1e-3, s=0.1, h=0.2: q ≈ 0.05. Per tratti sotto selezione stabilizzante (Gaussiana, ω² ~ 1-10 σ_P²) lo stock di varianza all'equilibrio (Lande/Turelli, House-of-Cards) è V_G ≈ 4 n_loci u V_s con V_s = ω² (da memoria, da verificare): con n=15, u=1e-3 per gamete (2u diploide), ω²=5 e V_s ~ 5, otteniamo V_G ≈ 4·15·1e-3·5 ≈ 0.3 in unità di σ_P² (arrotondato: varianza mantenuta di ordine 0.1-0.4 della varianza fenotipica). Questo giustifica h² di 0.2-0.5 come stato stazionario con mutazione 1e-3.

### 1.4 Ereditabilità (valori obiettivo)

Letteratura (da memoria, da verificare, salvo Dochtermann):
- Morfologia: h² ≈ 0.4-0.6 (Mousseau & Roff 1987; Roff).
- Storia di vita (fecondità, tempo di maturazione, longevità): h² ≈ 0.1-0.3 (Mousseau & Roff 1987: tratti di fitness h² medio ~0.26 vs morfologici ~0.46, da memoria).
- Comportamento/personalità: Dochtermann, Schwab & Sih (2015, Proc B) trovarono h² medio più alto per personalità (ripetibili) che per comportamento in generale; stime citate circa 0.2-0.5. La meta-analisi aggiornata (Dochtermann et al. 2019, J Hered, https://hal.inrae.fr/hal-03955422v1/file/Dochtermann_etal_JoH_2019.pdf) conferma h² moderato. Stime ripetute: ripetibilità media ≈ 0.37 (Bell, Hankison & Laskowski 2009, da memoria); h² comportamentale ≈ 0.24 (Stirling, Réale & Roff 2002, da memoria). Raccomandato per Primeva: h² personalità = 0.25-0.40 (stima prudente, evita sia varianza nulla sia determinismo).

### 1.5 Dominanza, epistasi, pleiotropia

- Dominanza: poco rilevante per tratti poligenici (stima: >90% della varianza genetica è additiva nella pratica, Hill, Goddard & Visscher 2008, da memoria). Mantenere h ∈ [0,0.3] solo sugli alleli deleteri e su 2-3 loci di grande effetto. Serve a produrre inbreeding depression e vigore ibrido.
- Epistasi: includere solo dove cambia l'esito: (i) interazione tra soglia di paura e circuiti di inibizione (epistasi di soglia: il tratto "prudenza" si manifesta solo se "vigilanza" supera una soglia), (ii) trade-off taglia x velocità di maturazione via funzione non lineare (l'energia di crescita dipende dal prodotto). Implementare come non-linearità del fenotipo (mappatura genotipo-fenotipo non lineare, es. sigmoide di somma di loci), non come tabella di coppie di loci. Su CPU è economico e ha senso: l'epistasi "composizionale" accelera l'evolvibilità.
- Pleiotropia: ogni locus ha 1-3 carichi w. Esempi di coppie reali: boldness-aggressività-attività (sindrome comportamentale, Sih et al. 2004, da memoria); taglia-età di maturazione (taglia adulta maggiore per maturazione tardiva); investimento nel cervello - dimensione dell'intestino/riserve. La correlazione genetica che ne risulta r_G = Σ_l w_{l,a} w_{l,b} / sqrt(Σ w_{l,a}² Σ w_{l,b}²) (loci condivisi). Per ottenere r_G target di ±0.3-0.6 condividere 30-50% dei loci tra due tratti.

### 1.6 Deriva, Ne, inbreeding

- Ne ≈ 4 Nm Nf / (Nm + Nf) con rapporto sessi sbilanciato; con harem/branco riproduttivo (solo la coppia alfa si riproduce) Ne può scendere a 10-25% del N censito. Perdita di eterozigosi per generazione: ΔH/H = -1/(2Ne). Con Ne=50 si perde l'1% per generazione; con Ne=10 il 5% (dimezzamento in ~14 generazioni). Essendo la varianza additiva V_A(t) = V_A(0)(1 - 1/(2Ne))^t, 200 generazioni con Ne=50 danno ≈ e^{-2} ≈ 13% della varianza iniziale se non c'è mutazione, ma con mutazione l'equilibrio drift-mutazione è V_A ≈ 2 Ne V_m (V_m ≈ 1e-3 V_E nella stima di Lynch, da memoria): con Ne=50 si ha ~0.1 V_E, cioè h² basso (~0.1). Quindi per ottenere h² ≈ 0.3 con Ne piccolo serve un tasso di mutazione per tratto più alto (V_m ≈ 5e-3 V_E) o popolazioni più grandi.
- Inbreeding depression: coefficiente di inbreeding F = probabilità di autozigosi; la fitness scende come W = W0·exp(-B·F) con B (carico letale in equivalenti) ≈ 3-5 per mammiferi selvatici (Ralls et al. 1988: ≈ 3.1 equivalenti letali, da memoria, da verificare). In simulazione ciò emerge dai loci deleteri recessivi (sez. 1.3): non serve imporre una formula, ma conviene verificare che B misurato sia 2-5.
- Evitamento dell'incesto: preferenza di accoppiamento con riconoscimento della parentela (r<0.125), tratto evolvibile; dispersione sessuale-specifica (giovani maschi/femmine lasciano il branco). Con pochi branchi questo è l'ingrediente principale per il flusso genico.
- Tenere viva la variazione: (1) metapopolazione con 5-10 branchi/mandrie e dispersione 5-10% per generazione; (2) migranti esogeni (1 individuo con genoma estratto dalla distribuzione di fondazione ogni 5-10 gen.) solo per esperimenti, dichiarato; (3) selezione frequency-dependent (predatori/prede, strategie di personalità: i produttori/scrocconi Hawk-Dove); (4) ambiente fluttuante (stagioni, carestie) che mantiene selezione bilanciata; (5) mutation rate adattivo moderato (non più di 2x); (6) non troncare mai la variazione con clamp stretti.

---

## 2. Personalità animale e sindromi comportamentali

### 2.1 Concetti

Personalità = differenze individuali consistenti nel tempo e nei contesti (Réale et al. 2007: 5 assi: timidezza-audacia, esplorazione-evitamento, attività, aggressività, socievolezza; da memoria, da verificare). Sindrome comportamentale = correlazione tra assi (Sih, Bell & Johnson 2004; da memoria). Pace-of-life syndrome (Réale et al. 2010; da memoria): stile di vita "veloce" (crescita rapida, maturità precoce, alta riproduzione, vita corta) correlato a audacia, aggressività, attività alta; "lento" il contrario. Evidenza empirica mista (Royauté et al. 2018 meta-analisi: supporto debole; da memoria). Quindi codificare la correlazione come parametro, non come legge.

### 2.2 Codifica proposta

Cinque assi genetici P1..P5 (z-score): boldness, aggressiveness, exploration, activity, sociability. Fenotipo:

P_i(t) = a_i + g_i + f_i(esperienza, età) + e_i, con
- a_i: media di specie (prior della specie: predatore più audace e aggressivo della preda);
- g_i: componente genetica (h² 0.3);
- e_i: effetto ambientale permanente di sviluppo (estratto una volta, dipende da condizione materna e dall'ambiente natale: "maternal effects");
- f_i: plasticità, aggiornamento in vita: ΔP_i = η_P · (esito - atteso) con η_P piccolo (0.01), che genera reversione lenta e dipendenza dall'esperienza (la plasticità dello stile è trattata nella personalità di Dingemanse et al. 2010 come reaction norm, da memoria).

Reaction norm (Dingemanse): P_i = (β0_i + β1_i · E) con β1 variabile tra individui (I x E): implementare come tratto genetico "plasticità" con h² 0.15.

Accoppiare i tratti con la sindrome: matrice G (sez. 7) con r_G(boldness, aggressiveness)=+0.4, r_G(boldness, activity)=+0.3, r_G(exploration, boldness)=+0.3, r_G(sociability, aggressiveness)=-0.2.

Ponte col cervello: i 5 assi modulano parametri del utility-AI: 
- boldness -> soglia di paura (scala dell'avversione verso minaccia), tasso di abituazione e scoring di fuga vs approccio;
- aggressiveness -> bias di utilità per azioni di attacco/contesa;
- exploration -> epsilon (o temperatura/UCB bonus) nel bandit contestuale: ε = ε0 · sigmoid(P_expl);
- activity -> costo/budget energetico di movimento, frazione di tempo di foraggiamento;
- sociability -> peso dei legami nell'apprendimento sociale e bias a stare vicino al branco.

Persistenza e ripetibilità: verificare che la ripetibilità R = V_individuo / V_totale del comportamento osservato risulti 0.2-0.5, che è l'ordine empirico (Bell et al. 2009, da memoria).

---

## 3. Neurobiologia dell'apprendimento per informare il cervello

### 3.1 Dopamina ed errore di predizione del reward (Schultz)

Schultz, Dayan & Montague 1997 (Science; da memoria): i neuroni dopaminergici codificano δ = r + γV(s') - V(s). Implementazione bandit/TD nel Primeva: Q(s,a) ← Q + α·δ, con α = α0 · (1 + b_N · saliency) modulato da tratti genetici (tasso di apprendimento α: h² 0.2). δ positivo imprevisto: potenzia; δ negativo (mancato reward): depressione sotto baseline. Aggiungere reward-prediction a livello di tecnica (mastery) e un "novelty bonus" iniziale (la dopamina risponde alla novità, Kakade & Dayan 2002).

Asimmetria apprendimento positivo/negativo: α+ ≠ α− (Niv et al. 2012; da memoria): α− > α+ in individui prudenti (timidi), < in audaci. Un modo semplice e biologicamente motivato per legare personalità e bandit: boldness ↑ -> α−/α+ ↓.

### 3.2 Abituazione e sensibilizzazione

Abituazione (Thompson & Spencer 1966; da memoria): la risposta a stimolo innocuo ripetuto decade esponenzialmente: R_n = R_0 · exp(-n/τ_h), con recupero spontaneo (τ_r ≫ τ_h). Specificità allo stimolo e dishabituation. Sensibilizzazione: stimoli intensi/nocivi aumentano la reattività generale per periodi τ_s; implementare come variabile di "arousal" A_s che sale con eventi di dolore e decade con τ_s = 10-50 min simulati. Costo: abituarsi a falsi allarmi riduce spreco di energia per fuga (utile alla preda), ma troppa abituazione aumenta mortalità (il predatore "vero" viene ignorato): tratto τ_h evolvibile, h² 0.2.

### 3.3 Condizionamento della paura ed estinzione (amigdala)

Condizionamento pavloviano: stimolo neutro (CS) associato a avversivo (US) -> risposta di paura condizionata, ottenuto in pochi accoppiamenti (anche one-shot per eventi intensi, LeDoux; da memoria). Estinzione = nuovo apprendimento inibitorio (non cancellazione), con rinnovamento/recupero spontaneo (Bouton; da memoria). Modello: due tracce: V_fear(CS) con aggiornamento Rescorla-Wagner ΔV = α(λ − ΣV) dove λ = intensità US; e V_inhib che cresce in estinzione e dipende dal contesto. Implementare "fear generalization" tramite kernel di similarità tra stimoli. Dipendenza dall'età: apprendimento della paura precoce è più duraturo (finestra sensibile).

### 3.4 Nocicezione vs dolore

Nocicezione: rilevazione periferica e riflesso (soglie ereditabili: es. TRPV1 ecc. per caldo). Dolore: esperienza affettiva modulata dal cervello (attenzione, contesto, stress: analgesia da stress). Modello a due stadi:

- n(t) = max(0, I(t) − θ_noc)^γ_n, con θ_noc genetico (soglia) e intensità I = danno al tessuto (HP perso/sec).
- Riflesso: se n > θ_ref, azione di ritiro immediata (bypassa utility-AI), costo tempo di reazione τ_ref ≈ 0.1-0.2 s.
- Affetto: p(t) = n(t) · (1 − c_att·att_focus) · (1 + s_sens) con s_sens = arousal di sensibilizzazione e att_focus = quota di attenzione dedicata a compito esterno (caccia/combattimento riducono dolore percepito: "analgesia da stress e da combattimento"). Il dolore entra come reward negativo r_p = −k_p · p nel bandit, e aggiorna V_fear del contesto. Dolore cronico: se lesione persiste, p decade lento (zoppia, minor attività, "guarding" del tratto danneggiato) -> modula velocità e probabilità di caccia, costo reale.
- Utilità: la funzione del dolore è insegnare a evitare e favorire guarigione (Williams 1993-tipo; da memoria). Un individuo con soglia troppo alta si danneggia (CIP: insensibilità congenita al dolore, mortalità giovanile), uno con soglia troppo bassa spreca opportunità. Tratto soglia con selezione stabilizzante naturale.

Importante come principio di design (e con cautela etica sul linguaggio): in Primeva "dolore" è una variabile funzionale del modello, non un'asserzione sulla sofferenza di sistemi simulati.

### 3.5 Avversione al cibo appresa (effetto Garcia)

Garcia & Koelling 1966 (da memoria): apprendimento one-trial, a ritardo lungo (ore), selettivo per modalità (gusto/odore <-> malessere gastrointestinale, non gusto <-> shock). Implementare: quando una condizione "malessere" M compare entro finestra T_w = 0-4 h dopo l'ingestione, ogni cibo ingerito riceve V_avers ← V_avers + λ·ω_i, con ω_i ponderazione per salienza/novità (gli alimenti nuovi vengono incolpati con più peso: neofobia). Neofobia come tratto (h² 0.3): prede più neofobiche, onnivori meno. Interazione con apprendimento sociale: la preferenza alimentare dei compagni (copiare cosa mangia la madre) riduce il rischio di avvelenamento.

### 3.6 Periodi critici/sensibili, imprinting, attaccamento

- Imprinting (Lorenz 1935; Bateson 1966, da memoria): finestra sensibile (ore-giorni nelle precoci, settimane nei mammiferi) in cui l'esposizione ad un oggetto fissa la preferenza sociale. Modello: sensibilità σ(age) = σ_max · exp(−(age−a_peak)²/(2w²)) con a_peak e w genetici; imprinting solo se σ>θ; la forza dell'attaccamento ai genitori ∝ ∫σ(age)·esposizione dt; conseguenze: preferenza sociale e di accoppiamento (imprinting sessuale), riconoscimento di specie e parenti.
- Attaccamento (Bowlby 1969; Harlow 1958; da memoria): la base sicura (contatto) riduce la risposta di stress e promuove l'esplorazione; deprivazione materna -> ansia, deficit sociali. Modello: il valore del "legame" B_ij cresce con prossimità e cura e riduce il cortisolo/arousal di j in presenza di i; effetto ritardato sulla tolleranza al rischio: bassi legami precoci -> boldness più alta o più bassa (dipende dalla specie; evitare di imporre).
- Questi legami già esistono in Primeva (parent/offspring/mate/packmate/owner): aggiungere la finestra sensibile come variabile ereditabile e il costo evolutivo della finestra (rischio di imprint su un oggetto sbagliato, es. su un predatore).

### 3.7 Gioco come pratica (Špinka et al. 2001, da memoria)

Training for the unexpected: il gioco allena il recupero dall'imprevisto (perdita di equilibrio) e la flessibilità motoria/emotiva, ma costa energia, tempo e rischio (ferite, predazione). Implementazione: azione "play" nei giovani con utilità ∝ (mastery incompleto + novità) e un moltiplicatore sul tasso di apprendimento delle tecniche motorie (α_play = 1.5-2x per il tempo giocato); costo energetico 1.3-2x BMR e rischio. Il gioco emerge se il vantaggio sul successo di caccia/fuga adulto supera il costo: confermare empiricamente. Predatori sociali giocano più (lotta, inseguimenti), prede (inseguimenti, salti).

### 3.8 Strategie di apprendimento sociale (Laland 2004; Rendell et al. 2011; da memoria)

Strategie: copy-when-uncertain (copiare quando le informazioni personali sono scarse/incerte), copy-successful (copiare individui di successo), copy-the-majority/conformity, copy-kin/copy-parents (bias di parentela), payoff-biased. Formalizzazione: probabilità di copiare l'azione a dal modello m:

P_copy(a) = σ(β_u·U + β_s·S_m + β_k·B_m + β_c·(f_a − 0.5)·k)

con U = incertezza personale (es. 1/(1+n_prove) o varianza del bandit), S_m = successo osservato, B_m = intensità del legame (già in Primeva), f_a = frequenza dell'azione tra i vicini, k = fattore di conformismo (>1 = conformista). I coefficienti β sono tratti ereditabili (h² 0.2): la selezione sceglierà la strategia (la letteratura teorica di Rendell et al. 2010, torneo, suggerisce che il social learning ha grande valore ma richiede una quota di apprendimento individuale; da memoria). Pitfall: cascate informazionali e conformismo verso pratiche cattive in ambienti mutevoli; mantenere un tasso di apprendimento individuale ≥ 10-20% e decadimento delle tradizioni.

### 3.9 Memoria di lavoro, attenzione e costo metabolico

- Il tessuto cerebrale costa ~ 2-3x (cerebro: ~ 11 kcal/kg/giorno ≈ 240-440 kcal/kg/die in mammiferi, ~ 20x per grammo il muscolo a riposo, Mink et al. 1981 / Aiello-Wheeler 1995; ordine di grandezza, da memoria sui valori). Aiello & Wheeler 1995 (https://web.math.princeton.edu/~sswang/literature_general_unsorted/aiello_wheeler95_curr_anthropol.pdf) propongono il compromesso cervello-intestino; ipotesi contestata (comparazioni successive non la confermano universalmente, vedi anche studi 2012 in Curr Anthropol). In Primeva: costo energetico per tick E_brain = c_b · M_brain^{0.86..1.0}, con M_brain = M_corpo^{0.75} · EQ. Questo vincola la capacità cognitiva con un costo reale.
- Capacità di attenzione: slot A ∈ {2..7} (limite di memoria di lavoro ~4 ± 1 chunk, Cowan 2001; da memoria). Costo di attenzione: C_att = c_a · A (lineare), costo di switch τ_sw per cambiare focus. Meccanica: gli stimoli ottengono salienza s_i = intensità · novità · rilevanza appresa; solo i primi A per salienza entrano nel processo decisionale; gli altri non esistono (inattentional blindness: es. predatore che non vede il secondo bersaglio). Compromesso vigilanza-foraggiamento (Beauchamp, Elgar; da memoria): la quota di tempo in vigilanza v riduce l'intake e riduce il rischio individuale; "many eyes" in gruppo: v_individuale diminuisce con n (modello di rischio R = (1−v_gruppo)). Tratto "vigilance" h² 0.3.

### 3.10 Innato vs appreso nella caccia e nell'anti-predazione

- Predatori: caccia in larga parte "innata + affinata": i ghepardi cuccioli mostrano sequenze motorie innate (inseguire, gettare, mordere) ma l'efficacia dipende dall'apprendimento e da pratica con la madre (Caro 1994, da memoria; i cuccioli di ghepardo catturano prede in modo efficace solo dopo ~ 12-15 mesi di addestramento). Lupi: tecnica di coordinazione appresa in branco, forte effetto di età (i giovani meno efficienti). Leoni: sviluppo prolungato, caccia cooperativa appresa socialmente (Packer; da memoria). Regola di design: il repertorio (azioni motorie, tecniche base) in parte innato (priori su azioni di inseguimento/morso con quasi-successi), la selezione delle prede, l'identificazione di punti deboli, la coordinazione in branco appresi (mastery).
- Prede: anti-predazione parzialmente innata (risposta a forme/odori di predatori: es. riconoscimento innato di segnali di allarme coespecifici) più apprendimento (predator-naïve prey sono fortemente svantaggiate in isole; Berger et al. 2001 alci; da memoria). Trasmissione sociale della paura (osservare un conspecifico spaventato basta a condizionare, Mineka & Cook 1988 nelle scimmie; da memoria). Quindi: V_fear iniziale per classi di stimolo "predatore" = prior genetico (ereditabile, con costo: falsi allarmi), il resto appreso.

---

## 4. I sensi come tratti evolvibili

### 4.1 Costi e benefici

I sensi sono tessuto costoso (la retina e il sistema visivo sono tra i più dispendiosi; Niven & Laughlin 2008 stimano costi elevati per fotorecettori e neuropilo visivo, da memoria). Parametri evolvibili:
- Visione: raggio di rilevamento R_v = R0 · (d_occhio/d0)^{0.5-1}, acuità, campo visivo totale e sovrapposizione binoculare (laterale vs frontale: preda con ampio campo e poca stereopsi, predatore con occhi frontali e profondità), sensibilità notturna (rapporto bastoncelli/coni). Costo: ∝ volume dell'occhio + processamento.
- Olfatto: numero di geni recettori olfattivi (OR) correlato al bulbo e alla sensibilità; nei mammiferi variano da ~ 800 a >2000 funzionali (Niimura 2014 ecc.; da memoria). Modello: sensibilità S_o = S0 · (n_OR/n0)^{0.5}, distanza di detezione sottovento R_o ∝ S_o · v_vento, costo ∝ n_OR (gene e bulbo).
- Udito: banda e sensibilità; raggio R_a, direzionalità; costo basso ma l'orecchio interno determina equilibrio e coordinazione (vedi sotto).
- Compromessi (sensory trade-offs): l'allocazione tra modalità è compromessa (investimento in occhi riduce il cervello disponibile per l'olfatto: Moran et al. 2015 per le visual vs olfactory in uccelli, da memoria).

### 4.2 Ecologia sensoriale predatore vs preda

Predatore: bisogna individuare la preda a distanza con precisione e stimare la distanza -> acuità, binocularità, olfatto per tracce. Preda: massimizzare tempo di allerta -> campo ampio (occhi laterali), udito/olfatto sottovento, scatto veloce. Modello di "detection game": il predatore rileva la preda a distanza d se P_det = 1 − exp(−(R_eff/d)^2) con R_eff dipendente da sensi, luce, copertura e attenzione allocata.

### 4.3 Indizi di paleoneurologia

- Olfatto: Zelenitsky, Therrien & Kobayashi (2009; https://pmc.ncbi.nlm.nih.gov/articles/PMC2660930) hanno calcolato il rapporto olfattivo (diametro massimo del bulbo / emisfero cerebrale) su 20 teropodi: dromeosauridi e tirannosauridi hanno bulbi grandi rispetto ai valori predetti, quindi olfatto acuto; il follow-up 2011 (https://pmc.ncbi.nlm.nih.gov/articles/PMC3203493) estende agli uccelli e Archaeopteryx. Implicazione per Primeva: predatore 25 kg (dromeosauride-simile) con olfatto sopra la media; erbivoro grande con olfatto moderato.
- Visione binoculare: Stevens (2006; https://complete.bioone.org/journals/journal-of-vertebrate-paleontology/volume-26/issue-2/0272-4634(2006)26[321:BVITD]2.0.CO;2/BINOCULAR-VISION-IN-THEROPOD-DINOSAURS/10.1671/0272-4634(2006)26[321:BVITD]2.0.CO;2.full) mappò 7 teropodi: allosauroidi con visione binoculare ~20° (simile ai coccodrilli), celurosauri (Velociraptor, Troodon, tirannosauridi) 45-60° (simile ai rapaci). Per il predatore bipede di Primeva: campo binoculare ~50° come valore iniziale; per la preda e l'erbivoro: ~10-20°, occhi laterali.
- Orecchio interno/cervello: gli endocasti mostrano che i canali semicircolari e la coclea riflettono locomozione e udito (Witmer & Ridgely; Walsh et al.; da memoria): per bipedi agili canali anteriori/posteriori grandi (equilibrio); la lunghezza della coclea correla con l'estensione delle frequenze udibili. Per Primeva: tratto "equilibrio" influenza la stabilità nello scatto/virata (ricevere salti e cambi di direzione) e udito moderato a basse frequenze per grandi erbivori.
- Cautela: rapporti EQ dei dinosauri sono incerti (Hurlburt; Jerison; da memoria) e non implicano apprendimento sociale. Usare solo come priors di sensi, non come "intelligenza".

---

## 5. Sviluppo

### 5.1 Crescita

Istologia ossea (Erickson et al.; Erickson et al. 2004, https://dx.doi.org/doi:10.1038/nature02699): per il T. rex la curva di crescita è sigmoide con massimo ~ 2 kg/giorno attorno ai 14-18 anni, cessazione della crescita a circa 18-20 anni; tirannosauridi raggiungono gigantismo accelerando il tasso rispetto ai parenti (vedi anche https://www.bio.fsu.edu/~gerick/dinogrowth.htm). Modello logistico (Erickson):

M(t) = M_adult / (1 + exp(−k (t − t_infl)))

con k e t_infl genetici-ambientali (moltiplicati dalla condizione nutrizionale), e t_infl ≈ 0.6-0.7 della durata fino alla maturità. Per i dinosauri piccoli (dromeosauridi) crescita più rapida e maturità a 3-5 anni (indicativo; da memoria, da verificare); per i sauropodi/grandi ornitischi maturità lenta ma crescita massima enorme. In Primeva adottare scale temporali compresse: 1 anno simulato = X ticks, maturità sessuale a circa il 40-60% del tempo alla taglia massima.

Valori di partenza (specie focali, indicativi, regolabili):
| Specie | Massa adulta | Maturità sessuale | Longevità | Tasso di crescita k (1/anno) |
|---|---|---|---|---|
| Predatore bipede (25 kg) | 25 kg | 3-4 anni | 12-15 | 1.0-1.3 |
| Preda quadrupede (80 kg) | 80 kg | 3-5 anni | 15-20 | 0.8-1.1 |
| Erbivoro difensore (1000 kg) | 1000 kg | 8-12 anni | 30-40 | 0.4-0.6 |

### 5.2 Mortalità giovanile e curve di sopravvivenza

Dinosauri: ritrovamenti nelle popolazioni di tirannosauridi mostrano picco di mortalità nei giovani e negli anziani (curva a "bagnarola" modificata; Erickson et al. 2006 Gorgosaurus/Albertosaurus; da memoria). Modello: hazard h(a) = h_juv·exp(−a/τ_j) + h_0 + h_sen·exp(a/τ_s), con h_juv ~ 0.3-0.7/anno per i piccoli (r-strategia); più alto per taglie piccole.

### 5.3 Nicchia ontogenetica

Giovani cacciano prede più piccole o diverse (es. giovani tirannosauridi più agili, "tirannosauri adolescenti" con sviluppo di morso e dieta diversa, Persons & Currie 2016, da memoria). Modello: le dimensioni delle prede selezionabili R_prey = r_min ≤ M_prey ≤ r_max(M_pred) con r_max ∝ M_pred^{0.7-1.0}; i giovani si sovrappongono meno con gli adulti (riducono la competizione intraspecifica e il cannibalismo), e i giovani dei prede stanno nel gruppo in zone sicure.

### 5.4 Storia di vita e compromessi

- Dimensione della covata vs cura: modello di Smith-Fretwell/Lack: fitness ∝ n·s(m) con m = investimento per figlio e s(m) sigmoide; la selezione trova n ottimale. Con cura parentale: s sale con la cura ma il genitore perde tempo di foraggiamento. Per Primeva: tratti: covata n (1-8), investimento per uovo/cucciolo, durata cura; con predazione sui piccoli. Dinosauri deponevano uova (clutch sizes da 10-30 in teropodi grandi: Varricchio et al. 2008, da memoria; teropodi come i troodontidi con cura parentale maschile). Primeva può usare "covate" nei predatori piccoli, cure intensive nei grandi erbivori.
- Compromessi: crescita veloce <-> longevità e capacità di riparazione; taglia grande <-> maturità tardiva e fecondità inferiore; investimento nel cervello <-> fecondità e crescita ("cost of brain": crescita cerebrale richiede cure parentali, Isler & van Schaik 2009; da memoria).

---

## 6. Co-evoluzione di morfologia e controllo in silico

- Sims 1994 (Evolving virtual creatures, SIGGRAPH; da memoria): morfologie e controllori co-evolvono in simulazione fisica; mostra come la fitness semplice porti a soluzioni inattese e talvolta degeneri (sfruttamento di bug fisici).
- Cheney et al. 2013/2014 (Unshackling evolution; soft robot; da memoria): encoding generativo CPPN, evoluzione di robot morbidi in voxel: forme diverse e movimenti non ovvi.
- Gupta et al. 2021 (DERL, https://arxiv.org/abs/2102.02202; https://pmc.ncbi.nlm.nih.gov/articles/PMC8494941): evoluzione su larga scala (anello esterno: mutazioni della morfologia; anello interno: RL per il controllore) con effetto Baldwin morfologico: la selezione favorisce morfologie che apprendono più rapidamente, con una "morphological Baldwin effect" e agenti più stabili ed efficienti energeticamente, con complessità ambientale che promuove intelligenza morfologica. Costo: migliaia di agenti addestrati con RL; computazionalmente alto (cluster CPU, tipicamente centinaia/migliaia di core; da memoria sui dettagli).
- Fattibilità: su CPU a nostra disposizione è fattibile (a) evoluzione di parametri corporei e di apprendimento in un ecosistema headless con apprendimento "leggero" (bandit/tabellare), 100-1000 generazioni, popolazioni 200-2000, (b) non realistica: morfologie articolate libere con RL profondo (serve GPU/cluster).
- Raccomandazione per Primeva:
  - Evolvere: massa corporea adulta e scalari di proporzioni (lunghezza arti -> velocità/economia), parametri sensoriali (occhio, OR, udito), allocazione cerebrale/attenzione, parametri di apprendimento (α, ε, abituazione), personalità, soglia nocicettiva, storia di vita (tasso di crescita, età di maturità, covata), strategie sociali (β).
  - Fissare: piano corporeo (biped vs quadruped), topologia del sistema di utilità, repertorio delle tecniche (si può far evolvere la "predisposizione" a tecniche ma non inventare nuove azioni), fisica.
  - Effetto Baldwin atteso: la selezione porta priors innati più vicini a ciò che si apprende in vita (es. paura di predatore), purché l'apprendimento abbia un costo e l'ambiente sia stabile (Hinton & Nowlan 1987; da memoria). Si può misurare nel tempo: la velocità di acquisizione di un comportamento in un individuo naïve, e quanto del comportamento è presente alla nascita.

---

## 7. Fitness e misura dell'evoluzione

- Fitness misurata solo come successo riproduttivo: LRS = numero di figli che raggiungono la maturità; con misurazione demografica (λ individuale, Fisher) e misure basate su discendenti a g generazioni (fitness di lungo periodo: discendenti dopo 3 generazioni evitando il bias a favore di grandi covate con alta mortalità).
- Fitness inclusiva (Hamilton): w_inc = w_diretta + Σ r_ij · b_j; regola di Hamilton rb > c. In Primeva i legami (parent/offspring/packmate) generano r misurabili dal pedigree: r (fratelli) = 0.5, cugini 0.125. Non usare w_inc come funzione obiettivo: lasciar emergere l'altruismo dalla selezione e validarlo ex post con regressioni (Price). I branchi con helper (aiuto alla prole) emergeranno quando r·b > c.
- Evitare funzioni di fitness degeneri: no ricompense per comportamenti proxy (distanza percorsa, cibo mangiato); no "fitness punteggio" per la fuga; la fitness è emergente. Pitfall tipici: sfruttamento di bug, creature immobili che evitano la mortalità, ipermutatori (mutation rate evolvibile), "tragedia dei commons" (sovrapascolo) e dinamiche Boom-bust. Mitigazioni: ecologia con risorse finite (capacità portante dalla vegetazione), costi metabolici per ogni tratto, estinzioni e popolazioni riavviate da stati intermedi, nessun reward per proxy.
- Metriche di evoluzione aperta: (1) novità comportamentale (distanza tra distribuzioni di azioni/strategie); (2) diversità genetica (eterozigosi H, varianza additiva, distanza tra genomi, numero di aplotipi); (3) attività evolutiva di Bedau & Packard (da memoria): numero di componenti adattativi con "attività" persistente; (4) conteggio di nicchie occupate; (5) complessità (dimensioni cerebrali, uso di tecniche); (6) rapporto h² realizzata (risposta/selezione) = R/S (equazione dell'allevatore).
- Selezione: stimare differenziali di selezione S_k = Cov(w/w̄, z_k) e gradienti β = P^{-1} S (Lande & Arnold 1983; da memoria), utili per vedere quali tratti sono selezionati e se la selezione è direzionale/stabilizzante/disruptiva (γ).

---

## 8. Disegno raccomandato

### 8.1 Elenco dei ~25 tratti ereditabili

Unità: z-score alla fondazione, con valore di default per specie. h² = ereditabilità alla fondazione; σ_mut = SD della mutazione per locus (unità allelica); costo = principale prezzo di fitness.

| # | Tratto | Gruppo | h² | σ_mut | Costo / vincolo |
|---|---|---|---|---|---|
| 1 | Massa adulta (M) | morfologia | 0.55 | 0.05 | metabolismo ∝ M^0.75, maturità tardiva |
| 2 | Lunghezza arti (relativa) | morfologia | 0.5 | 0.05 | economia di velocità vs. stabilità/costo di crescita |
| 3 | Massa muscolare relativa (potenza di scatto) | morfologia | 0.4 | 0.06 | metabolismo basale, calore |
| 4 | Armamento/difesa (artigli, corna, osteoderma) | morfologia | 0.4 | 0.06 | peso, costo crescita; solo per specie con difesa |
| 5 | Dimensione occhio / acuità | senso | 0.45 | 0.06 | tessuto costoso ∝ volume, rischio |
| 6 | Sovrapposizione binoculare | senso | 0.35 | 0.06 | trade-off con campo visivo laterale |
| 7 | Numero recettori olfattivi / bulbo | senso | 0.45 | 0.07 | tessuto, spazio cranico |
| 8 | Sensibilità uditiva | senso | 0.4 | 0.06 | costo modesto |
| 9 | Dimensione cervello relativa (EQ) | cognizione | 0.4 | 0.05 | ~20x muscolo per grammo; ritarda sviluppo |
| 10 | Slot di attenzione A | cognizione | 0.3 | 0.06 | c_a per slot, costo di switch |
| 11 | Tasso di apprendimento α | cognizione | 0.25 | 0.06 | instabilità/overfitting con α alto |
| 12 | Asimmetria α−/α+ (cautela) | cognizione | 0.2 | 0.06 | modifica il rapporto rischio/esplorazione |
| 13 | Tasso di abituazione (τ_h) | cognizione | 0.2 | 0.06 | insensibilità ai pericoli reali |
| 14 | Soglia nocicettiva θ_noc | cognizione | 0.35 | 0.06 | lesioni (alta) / fuga eccessiva (bassa) |
| 15 | Boldness | personalità | 0.3 | 0.07 | rischio di predazione/lesioni vs. cibo |
| 16 | Aggressività | personalità | 0.3 | 0.07 | lesioni, tempo |
| 17 | Esplorazione (ε) | personalità | 0.3 | 0.07 | rischio, energia |
| 18 | Attività | personalità | 0.3 | 0.07 | energia di movimento |
| 19 | Socialità | personalità | 0.3 | 0.07 | competizione/parassiti vs. protezione |
| 20 | Pesi di social learning (β_u, β_s, β_k, k_conf) | cognizione sociale | 0.2 | 0.07 | informazione errata |
| 21 | Finestra sensibile (centro, ampiezza) | sviluppo | 0.3 | 0.06 | rischio di imprinting sbagliato |
| 22 | Tasso di crescita k | storia di vita | 0.35 | 0.05 | vulnerabilità/longevità ridotta |
| 23 | Età di maturità sessuale | storia di vita | 0.25 | 0.05 | mortalità prima di riprodursi |
| 24 | Covata/investimento per prole | storia di vita | 0.2 | 0.06 | cure, mortalità adulto |
| 25 | Vigilanza (frazione di tempo) | comportamento | 0.3 | 0.06 | riduce intake |
| 26 | Neofobia alimentare | comportamento | 0.3 | 0.07 | meno dieta, meno avvelenamento |
| 27 | Preferenza/riconoscimento della parentela (outbreeding) | riproduzione | 0.25 | 0.06 | pool di partner ridotto |
| 28 | Tasso di mutazione (fisso, non evolvibile) | genomica | – | – | evitare ipermutatori |

### 8.2 Correlazioni genetiche (matrice sparsa, r_G target)

Implementare tramite loci pleiotropici condivisi (fraz. di loci condivisi ≈ |r_G|·1.0):
- Boldness–Aggressività +0.4; Boldness–Attività +0.3; Boldness–Esplorazione +0.3; Aggressività–Socialità −0.2; Attività–Esplorazione +0.2.
- Pace-of-life: (Boldness, Attività, Tasso di crescita k) +0.3; k–Longevità/maturità tardiva −0.3 (da pleiotropia antagonista).
- Massa M – Età maturità +0.5; M – Covata −0.3; M – Velocità di crescita k −0.4.
- Cervello EQ – Maturità +0.3; EQ – Covata −0.2; EQ – Occhio/olfatto: allocazione −0.2.
- Occhio–binoculare +0.3 (ma binoculare–campo totale −0.5 come trade-off morfologico).
- Soglia nocicettiva – Boldness +0.2 (alta soglia, audacia).
Verificare che la matrice G risultante sia positiva-semidefinita (ottenuta automaticamente con loci pleiotropici).

### 8.3 Modello del dolore (riepilogo implementativo)

```
n = max(0, I - theta_noc)^gamma;        // gamma ~ 1.2
if (n > theta_ref) reflex_withdraw();   // ~0.15 s, bypassa l'utility
p = n * (1 - c_att * att_task) * (1 + arousal);   // c_att ~ 0.3-0.5
r_pain = -k_p * p;  bandit.update(context, action, r_pain);
fear[ctx] += alpha_f * (p - fear[ctx]);            // Rescorla-Wagner
arousal += 0.2*p; arousal *= exp(-dt/tau_s);       // sensibilizzazione
if (injury_persistent) speed *= (1 - m_limp * p_chronic);
```
Parametri: θ_noc ~ N(μ, σ) con μ specifico; k_p scalato in modo che una ferita grave pesi quanto ~ 5-10 volte un pasto. Esiti attesi: calo del rischio di ferita in specie con difese; bassa soglia -> comportamento evitante.

### 8.4 Modello dell'attenzione

Stimoli i con salienza s_i = I_i · (1 + novità) · (1 + V_appreso). Slot A: prendi i top-A. Costo: E_att = c_a·A·(1 + 0.5·carico). Switch: τ_sw = 0.2-0.5 s di penalità. Vigilanza v: quota di slot riservata al monitoraggio dell'ambiente (quando si mangia), con reintegrazione ogni T_scan. Effetti: l'attenzione in foraggiamento riduce rilevamento predatore con probabilità (1 − v). In gruppo: rilevamento collettivo P = 1 − Π(1 − p_i).

### 8.5 Schedule di sviluppo

Stadi: embrione/uovo -> neonato/schiusa -> giovane dipendente (cura, imprinting, gioco) -> subadulto (dispersione, nicchia ontogenetica) -> adulto riproduttivo -> senescente.
- Imprinting: finestra [a_peak ± w] (es. 0-20% del tempo alla maturità).
- Periodi sensibili per la paura e la socializzazione: finestra 10-40% della maturità.
- Maturità: quando M ≥ f_mat · M_adult e condizione > soglia (maturità plastica: la fame ritarda).
- Cura parentale: durata d_c (genetica); la prole sopravvive solo se vicino al genitore.
- Mortalità: curva a bagnarola (sez. 5.2).
- Mastery: tasso di apprendimento delle tecniche aumentato nei giovani (α_giov = 2·α) e in gioco; plasticità cerebrale decresce con l'età (α(t) = α_∞ + (α_0 − α_∞) exp(−t/τ_p)).

### 8.6 Piano sperimentale

1. Validazione di base (nessuna selezione): deriva neutra per 100 generazioni; misurare tasso di perdita di eterozigosi vs 1/(2Ne), distribuzione del tratto, nessuna corrente su h².
2. Selezione senza costi: controllo negativo (atteso: super-creature: occhi/cervello massimi) per verificare che i costi siano necessari.
3. Selezione con costi: evoluzione di 500 generazioni, 5 repliche; misurare per generazione: media/varianza dei tratti, h² (regressione figlio-genitore medio e animal model dal pedigree), correlazioni genetiche stimate, F e inbreeding depression, Ne, LRS, mortalità per fase, densità, estinzioni.
4. Esperimenti mirati: (a) rimuovere predatori e osservare perdita di anti-predazione (rilassamento della selezione, e costo); (b) introdurre carestie (selezione disruptiva su ritmo di vita); (c) alterare la cura (parentale) per testare compromessi covata/cura; (d) test Baldwin: confronto di apprendimento in naïve vs appreso a diverse generazioni; (e) con e senza apprendimento sociale.
5. Statistica: più repliche indipendenti (≥10 semi) e intervalli di confidenza; confronto con modelli nulli; per ciascuna misura prevedere un risultato "falsificabile".

### 8.7 Esiti emergenti attesi

- Predatore 25 kg: evoluzione verso olfatto e visione frontale moderati-alti, attenzione e cervello più grandi (se le prede sono mobili e il branco richiede coordinazione), maggior socialità e gioco giovanile; caccia in gruppo con cura prolungata dei giovani; costo: maturità più tardiva e clutch ridotte.
- Preda 80 kg: campo visivo ampio, vigilanza alta, soglie di paura basse, neofobia maggiore; strategie di conformità per le fughe; tendenza a mandrie più grandi con dilution; bassa audacia.
- Erbivoro 1000 kg: difese (taglia, armamento) più che cognizione; crescita lenta, pochi giovani con cure; relativamente bassa selezione sul cervello; alta soglia nocicettiva ma ancora vincolata.
- Sindromi: correlazioni boldness-attività-crescita emergono se la selezione le favorisce (pace-of-life), ma non sono garantite: misurare.
- Possibile: speciazione cognitiva o polimorfismi stabili (strategie "audace" vs "timida") grazie a frequency dependence.

### 8.8 Pitfalls

1. Collasso della varianza in popolazioni piccole -> h² svanisce: usare metapopolazione, mutazioni adeguate, Ne ≥ 100.
2. Ipermutatori o mutation rate evolvibile -> instabilità: tenere il tasso fisso.
3. Mutazione "troppo gentile" (sigma troppo piccola) -> nessuna evoluzione visibile in 200 generazioni; troppo grande -> rumore. Calibrare con test di risposta alla selezione R = h²S.
4. Mancanza di costi -> super-creature; costi troppo alti -> estinzione.
5. Sovrapopolamento/estinzione ciclica: regolare capacità portante e predazione (Lotka-Volterra instabile); usare risorse rinnovabili con saturazione.
6. Confondere plasticità e genetica: separare ambiente e genotipo nelle misure (design di allevamento comune "common garden" in simulazione: stesso ambiente per genotipi diversi).
7. Il cervello appreso sovrascrive i priors genetici se α è troppo alto: l'evoluzione non vede il tratto. Mantenere priors che pesano all'inizio (prior-strength) e studiare effetto Baldwin.
8. Fitness proxy e reward hacking: non ricompensare comportamenti.
9. Apprendimento sociale -> tradizioni negative e perdita di diversità comportamentale: conservare un tasso di apprendimento individuale e sparizioni di tradizioni.
10. Tamed creatures con cervello condiviso: l'addomesticamento è selezione artificiale; se un cervello è condiviso tra molti individui, la "memoria" non è individuale e il costo cognitivo è scambiato; separare chiaramente cervello innato (genoma) e cervello appreso (per individuo), e decidere se il cervello condiviso agisca come cultura (tradizione di specie) con ereditarietà non genetica.
11. Determinismo/performance: tenere la simulazione deterministica per seed per riprodurre le curve; log di pedigree compatto (parent ids, genomi alla nascita).
12. Etica e linguaggio: "dolore" è una variabile funzionale; evitare di sovrainterpretare.

---

## 9. Limiti del rapporto

I numeri di h² e le citazioni non verificate sono ordini di grandezza da memoria; vanno controllati prima di usarli come claim. La verifica web ha confermato l'esistenza e i contenuti principali di: Dochtermann et al. 2015/2019, Gupta et al. 2021, Zelenitsky et al. 2009/2011, Stevens 2006, Erickson et al. 2004 e Aiello & Wheeler 1995. Tutto il resto (Schultz 1997, Garcia & Koelling 1966, Špinka 2001, Laland 2004, Réale 2007, Sih 2004, Sims 1994, Cheney et al., Hinton & Nowlan 1987, Lande & Arnold 1983, ecc.) è "(da memoria, da verificare)" e privo di URL.
