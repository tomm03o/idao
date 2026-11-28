# 09 - Video di animali reali e stima della posa come segnale di training per la locomozione di Primeva

Data: 2026-11-28. Autore: ricerca interna (visione + animazione di personaggi).

## 0. Nota sulle fonti e sul metodo

- La ricerca web (WebSearch, modalita' standard) e' stata usata. Ha confermato alcuni fatti e ne ha lasciati altri non verificati. Convenzione usata nel testo:
  - **[V]** = verificato con la ricerca in questa sessione (con URL).
  - **[M]** = da memoria, **da verificare** prima di qualunque decisione contrattuale.
- Nessun URL e' stato inventato. Gli URL citati sono solo quelli comparsi nei risultati di ricerca.
- Le licenze sono il punto piu' fragile: le pagine delle licenze dei pesi dei modelli spesso non sono indicizzate. **Nessuna licenza in questo documento va considerata parere legale**; prima dell'uso commerciale serve una verifica sul testo originale (e, per i dataset, sul testo di ogni singola sorgente di immagini).
- Il documento e' scritto per un gioco commerciale ("Primeva") con creature ispirate ai dinosauri, locomozione appresa con RL su corpi a muscoli simulati (MuJoCo ora, Isaac Lab poi). L'ambiente attuale e' una macchina Linux solo CPU.

## 1. Sintesi esecutiva (la risposta breve per il cliente)

1. I video di animali reali **possono aiutare**, ma poco e in modo indiretto: come fonte di **statistiche di andatura** (frequenza di passo, duty factor, sfasamenti, range articolari, rapporto altezza dell'anca/lunghezza passo) piu' che come traiettorie da copiare.
2. La stima di posa 2D e' matura per mammiferi e discreta per uccelli; la posa **3D metrica** da video monoculare resta rumorosa (errori di decine di gradi sugli angoli articolari distali, scala ambigua, piedi/contatti incerti). Per un'andatura veloce e' peggio.
3. Il collo di bottiglia vero e' il **gap morfologico**: un teropode da 25 kg ha coda lunga contro-bilanciante, busto orizzontale e femore corto; uno struzzo/emu ha busto piu' eretto e coda quasi assente. Copiare i keypoint dell'uccello su un teropode con RL produce o un inseguimento fisicamente impossibile o un movimento "da uccello" che non e' quello della creatura.
4. La strada con miglior rapporto beneficio/rischio: **usare i video per parametrizzare il reward di andatura che gia' abbiamo** (fase periodica) e per fornire **range e prior sui giunti**, non per fare tracking DeepMimic frame per frame.
5. Dal punto di vista legale, la via sicura e' **riprese proprie** (zoo/fattorie con permesso scritto) o **footage stock con licenza esplicita** o **librerie di mocap animale acquistate**. Scaricare da YouTube per training commerciale e' rischioso (termini di servizio e diritto d'autore).
6. Diversi modelli/dataset di punta hanno licenze **non commerciali** (famiglia SMAL del Max Planck [V]; pesi SuperAnimal: licenza non confermata, indizi di clausola accademica [V parziale]). Alcuni sono permissivi (AP-10K CC-BY-4.0 [V]; ViTPose Apache-2.0 secondo la scheda HF [V parziale]).
7. Su CPU: estrazione di keypoint da pochi clip e statistiche di andatura sono **fattibili** (lento ma accettabile, offline). Ricostruzione 3D di forma/posa (SMAL/BITE/4D) e training RL con imitazione su larga scala richiedono **GPU**.
8. Beneficio atteso: **medio** per il bipede da 25 kg (uccelli analoghi, ottima letteratura di biomeccanica), **basso-medio** per il quadrupede da 80 kg (analoghi disomogenei), **basso** per l'erbivoro da 1000 kg (video di rinoceronti/ippopotami/elefanti danno principalmente statistiche; la dinamica e' dominata da massa e Froude).
9. Proposta: pipeline minimale a 4 stadi (acquisizione licenziata, keypoint 2D su CPU, statistiche, parametrizzazione del reward di fase) con test di accettazione quantitativi (sezione 7).
10. Decisione consigliata: **non** investire ora in imitazione da video; investire in 1-2 settimane in statistiche di andatura da 5-10 clip licenziati per calibrare il reward.

## 2. Stato dell'arte della stima di posa animale

### 2.1 Stima 2D

**DeepLabCut (DLC) e SuperAnimal (Ye et al., 2024).** SuperAnimal e' pubblicato su Nature Communications (giugno 2024, vol. 15, art. 5165, DOI 10.1038/s41467-024-48792-2) [V: https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880 ]. Offre due modelli fondazionali: **SuperAnimal-TopViewMouse** (addestrato su TopViewMouse-5K) e **SuperAnimal-Quadruped** (addestrato su Quadruped-80K, oltre 85.000 immagini complessive, inclusi dati da iNaturalist), con oltre 45 specie coperte e senza etichette aggiuntive [V]. I modelli sono ospitati su Hugging Face (organizzazione `mwmathis`, DeepLabCutModelZoo) [V, nome esatto del repo da verificare]. Punti di forza: zero-shot ragionevole su quadrupedi laterali, fine-tuning con poche decine di frame, robusto a sfondi naturali. Limiti per noi: lo scheletro del modello Quadruped e' pensato per **mammiferi quadrupedi** (circa 39 keypoint, da verificare [M]); **non** copre uccelli bipedi ne' rettili a postura sdraiata; il top-view e' per roditori da laboratorio e per noi inutile.

**ViTPose / ViTPose++ (Xu et al.).** Backbone ViT semplice con testa leggera; ViTPose++ unifica pose di persone, animali e altro con mixture-of-experts e usa AP-10K e APT-36K per gli animali [V: https://arxiv.org/abs/2212.04246v2 ]. Codice ufficiale: https://github.com/ViTAE-Transformer/ViTPose (indicato nell'articolo [V]). Per la versione portata su Hugging Face Transformers (`usyd-community/vitpose-plus-small`, `vitpose-base`) la scheda riporta licenza Apache-2.0 [V parziale: https://huggingface.co/usyd-community/vitpose-plus-small ]. Attenzione: licenza del codice/pesi Apache-2.0 **non** annulla eventuali vincoli dei dati di training (vedi sezione 3).

**Dataset 2D.**
- **AP-10K** (Yu et al., NeurIPS 2021 Datasets): 10.015 immagini, 54 specie, 23 famiglie; il repository ufficiale dichiara CC-BY-4.0 [V: https://github.com/superz678/ap-10k ].
- **APT-36K** (Yang et al., NeurIPS 2022 Datasets): 2.400 clip video, 30 specie, 15 frame per clip, 36.000 frame annotati con tracking [V: https://aitopics.org/doc/conferences:9C6C45BD ; arXiv 2206.05683]. Licenza non trovata: **da verificare** sul repository.
- **Animal Kingdom** (Ng et al., CVPR 2022): azioni, pose e attributi di animali selvatici con video da internet; usato anche da RLWAV (2024) [V parziale]. Licenza non trovata: da verificare.
- **Animal3D** (Xu et al., 2023): 3.379 immagini, 40 specie di mammiferi, con annotazioni di posa/forma 3D su SMAL [V: https://arxiv.org/abs/2308.11737v2 ]. Licenza non trovata: da verificare.

**Uccelli.** Il panorama e' molto piu' povero dei mammiferi. Dataset come CUB-200 (per pose parziali) e modelli parametrici di uccelli (es. AVES, Marcovaldi et al. [M]; "BirdSAM"/altri [M]) sono per uccelli volanti/piccoli. Non esiste (a nostra conoscenza, [M]) un modello fondazionale validato per **bipedi corridori** (struzzo, emu, casuario). Per loro si consiglia **fine-tuning di DLC o ViTPose con 100-300 frame annotati a mano** per ciascuna specie, cosa che entro poche ore di lavoro umano e' fattibile.

**Rettili/coccodrilli.** Praticamente nessun dataset pubblico di pose; fine-tuning obbligatorio.

### 2.2 Forma e posa 3D da immagine/video

- **SMAL** (Zuffi et al., CVPR 2017, "3D Menagerie"): modello lineare di forma per mammiferi quadrupedi (leoni, tigri, cavalli, bovini, ippopotami, cani) [V: https://smal.is.tue.mpg.de/ ; https://arxiv.org/pdf/1611.07700 ]. **SMALR** (2018) aggiunge texture e cattura da immagini [V: https://ps.is.tuebingen.mpg.de/code/smalr-capturing-animal-shape-and-texture-from-images ]. Licenza: "PS:License 1.0" del Max-Planck-Gesellschaft [V: https://is.mpg.de/ps/code/smal ]; la licenza correlata del modello SMAL+ (AWOL) e' per **ricerca scientifica non commerciale** e **vieta di usare il modello per addestrare metodi per uso commerciale**; per usi commerciali contattare ps-license@tue.mpg.de [V: https://awol.is.tue.mpg.de/license.html ]. Si assuma la stessa restrizione per SMAL/SMALR/BARC/BITE/Animal3D finche' non verificato diversamente.
- **BARC** (Rueegg et al., 2022) e **BITE** (Rueegg et al., 2023): cani, regressione di SMAL con prior di razza e contatto con il suolo [M]. Solo cani.
- **MagicPony** (Wu et al., CVPR 2023), **Ponymation** (Sun et al., 2024), **4D-Animal** e simili: ricostruzione 3D articolata di animali **senza** modello parametrico predefinito, da collezioni di immagini/video monoculari; qualita' buona su cavalli/uccelli, ma modelli e pesi tipicamente legati a licenze di ricerca [M, da verificare tutte].
- **Sollevamento 3D monoculare** (2D->3D con reti tipo VideoPose3D o con prior di scheletro): per animali non esistono grandi dataset 3D; si usano dati sintetici o SMAL. Errore tipico sulla posa metrica: alto, soprattutto in profondita' e sugli arti distali.
- **Multi-vista**: DLC multicamera/Anipose, OpenMonkeyStudio e analoghi in laboratorio; richiede calibrazione e piu' camere sincronizzate. E' il metodo piu' **accurato** (errori di pochi mm in laboratorio), ma richiede riprese controllate (zoo, recinto).

### 2.3 Accuratezza e modi di fallimento

- Quadrupedi in vista laterale, buona illuminazione: PCK/AP alti (AP-10K: AP intorno a 70-80 per i migliori modelli, [M]); piedi e punte: peggiori.
- Fallimenti noti: **occlusione** dell'arto controlaterale in vista laterale (scambio sinistro/destro: critico per la fase!), **motion blur** a velocita' elevata, **sfocatura/foreshortening** in vista frontale/posteriore, **pelo/piume** che nascondono le articolazioni (l'articolazione "ginocchio" dell'uccello e' in realta' la caviglia; il vero ginocchio e' sotto le piume: errore sistematico di annotazione), **animali molto grandi** con pelle spessa (rinoceronte, elefante): giunti poco visibili.
- Pose 3D: ambiguita' di scala e profondita'; il suolo/contatti va stimato a parte.
- Specie fuori distribuzione: caduta marcata senza fine-tuning.

### 2.4 Costo di calcolo

- **CPU**: DLC con backbone ResNet-50 o HRNet-w32 in inferenza: circa 0,5-3 s/frame a 1080p con CPU a pochi core [M, stima]; clip di 10 s a 30 fps (300 frame) = 3-15 minuti. ViTPose-small simile; ViTPose-huge impraticabile. Fine-tuning su CPU: possibile con pochi centinaia di frame ma ore.
- **GPU**: 20-100x piu' veloce; il fine-tuning di un modello su 200 frame e' questione di minuti. SMAL/BITE/4D richiedono GPU (ottimizzazione per frame).

## 3. Licenze e percorso legale

### 3.1 Tabella riassuntiva (stato a 2026-11-28)

| Risorsa | Licenza trovata | Uso commerciale? | Stato |
|---|---|---|---|
| DeepLabCut (codice) | LGPL-3.0 [M] | Si', con rispetto dell'LGPL (link dinamico/uso come strumento offline: nessun problema pratico) | da verificare nel LICENSE del repo |
| Pesi SuperAnimal / Model Zoo | Un record Zenodo del Model Zoo riporta "Modified MIT" **solo accademico non commerciale**, contattare Mackenzie Mathis per uso commerciale [V parziale: https://zenodo.org/records/14016777/export/json ; non e' certo che si riferisca a SuperAnimal] | **Non assumere** | Contattare gli autori prima |
| ViTPose / ViTPose++ | Apache-2.0 (scheda HF) [V parziale] | Il codice/pesi si'; i pesi sono pero' addestrati su dataset di terzi (COCO, AP-10K, ecc.) con propri termini | Verificare LICENSE ufficiale |
| AP-10K | CC-BY-4.0 [V] | Si', con attribuzione (le immagini originali sono di terzi: verificare) | OK con cautela |
| APT-36K | non trovata | Ignoto | Da verificare |
| Animal Kingdom | non trovata | Ignoto | Da verificare |
| Animal3D | non trovata | Ignoto | Da verificare |
| SMAL / SMALR | PS:License 1.0 MPG, non commerciale [V parziale] | **No** senza licenza commerciale MPG (ps-license@tue.mpg.de) | Contattare MPG |
| BARC, BITE, MagicPony, Ponymation, 4D-Animal | non verificate | Presumibilmente di ricerca | Da verificare tutte |

Nota concettuale importante: la **motion derivata** (curve di angoli o statistiche misurate su un video) e' un **fatto fisico/misura**, non un'opera protetta dello strumento di analisi; tuttavia (a) le clausole "non usare il modello per addestrare/ottenere prodotti commerciali" (come quella del SMAL+) possono estendersi agli output in senso contrattuale; (b) il **video sorgente** ha un copyright autonomo. Quindi: con strumenti a licenza permissiva e video propri o licenziati il rischio e' minimo.

### 3.2 Video

- **YouTube**: i Termini di servizio (da verificare nella versione corrente [M]) vietano di accedere ai contenuti con mezzi diversi dal player/download autorizzato, e il copyright resta del caricatore; i video con licenza "Creative Commons" su YouTube sono CC-BY, ma la licenza copre il video, e le clausole sull'uso per training sono comunque da valutare. **Sconsigliato** per training commerciale senza liberatoria.
- **Footage stock** (es. servizi commerciali di stock video): acquistare una licenza **che consenta esplicitamente analisi/uso per produrre dati derivati e per machine learning**; molti contratti sono silenti o proibiscono l'uso per addestrare IA. Chiedere conferma scritta.
- **Riprese proprie** in zoo/fattorie/santuari con **permesso scritto** (accordo di ripresa, diritti sull'uso dei dati, assicurazione), idealmente con 2+ camere sincronizzate e un riferimento di scala (asta graduata, marker a terra). E' la strada tecnicamente e legalmente migliore.
- **Librerie di mocap animale acquistate**: esistono librerie commerciali di animazione animale (es. pacchetti di mocap di cavalli/cani/uccelli sui marketplace); la qualita' e' variabile e la copertura di bipedi corridori e grandi erbivori e' scarsa [M, non verificato nome per nome]. Prima dell'acquisto verificare che la licenza permetta uso in addestramento di policy RL (non solo come animazione scheletrica).
- Aggiungere per ogni clip una **scheda di provenienza** (URL/contratto, data, licenza, specie, velocita' stimata) nel repository: serve a un audit.

### 3.3 Percorso raccomandato

1. Riprese proprie (priorita' 1) per struzzo/emu (fattorie e zoo), maiale/tapiro/varano (zoo), rinoceronte/ippopotamo/elefante (zoo).
2. Stock con licenza scritta per le velocita' elevate non ottenibili in recinto.
3. Strumenti con licenza permissiva (ViTPose Apache-2.0 + addestramento proprio su dati propri; DLC LGPL con fine-tuning su frame propri). Evitare SMAL e pesi con clausola non commerciale, a meno di licenza.
4. Registro di conformita' e parere legale prima del rilascio.

## 4. Dai keypoint al segnale di training

### 4.1 Pre-elaborazione

1. **Keypoint 2D** per frame (con confidenza), filtrati (Savitzky-Golay o One Euro), con rimozione di scambi sinistro/destro tramite continuita' temporale.
2. **Scala** metrica: usare la lunghezza di un segmento noto (tarsometatarso di uno struzzo adulto ~0,4-0,5 m [M]) o un oggetto di riferimento; la stima della velocita' di avanzamento in m/s richiede camera ferma o stabilizzata e un riferimento a terra (omografia del piano).
3. **Contatti**: da velocita' del piede (soglia relativa alla velocita' del corpo) e quota del piede rispetto al suolo stimato; la fase di appoggio si ottiene piu' stabilmente dalla **velocita' orizzontale del piede nel riferimento del corpo** (appoggio = piede quasi fermo nel mondo).
4. **Normalizzazione dinamica**: numero di Froude Fr = v^2/(g h) con h altezza dell'anca da terra. Animali dinamicamente simili (stesso Fr) mostrano stessi duty factor e lunghezze di passo relative (legge di Alexander e Jayes). Si converte la velocita' del video a Fr e poi a velocita' della creatura: v_creatura = sqrt(Fr g h_creatura); la frequenza di passo f scala come f proporzionale a sqrt(g/h) a Fr uguale. Questo e' l'unico modo difendibile per trasferire statistiche tra scale molto diverse (25 kg vs 1000 kg).
5. **Pose 3D** solo se multi-vista; altrimenti restare in 2D (vista laterale) e usare **angoli articolari planari** nel piano sagittale, che per l'andatura sono il 90% dell'informazione.

### 4.2 Ritargeting a scheletro diverso

- Uccello -> teropode: l'uccello non ha lo stesso rapporto di segmenti (femore corto e quasi orizzontale, tibiotarso lungo, tarsometatarso lungo, il "ginocchio" nascosto). Corrispondenze: anca->anca, ginocchio vero (fra femore e tibiotarso) -> ginocchio, caviglia ("ginocchio" visibile) -> caviglia (intertarsale), metatarso -> metatarso, dita -> dita. Il **tronco** e la **coda** non hanno equivalenti; la coda del teropode, con massa e funzione di contrappeso, va gestita con un obiettivo di bilanciamento e non copiata.
- Rinoceronte -> ceratopside: ottimo allineamento di plan corporeo, ma i ceratopsidi forse avevano postura degli arti anteriori piu' sprawling o semi-eretta (dibattito [M]); il rinoceronte da' un limite superiore di range articolare.
- Il ritargeting via **IK con vincoli** (scala segmenti, mantenimento contatti, limitazione dei range) e' standard; in alternativa RL "retargeting by physics" (SFV mostra che il retargeting a nuove morfologie avviene tramite RL stesso, [V parziale: https://astro.paperswithcode.com/paper/sfv-reinforcement-learning-of-physical-skills ]).

### 4.3 Tre modi di usarli (in ordine di rischio crescente)

A. **Solo statistiche di andatura** (consigliato): frequenza di passo vs Fr, duty factor per arto, sfasamenti tra arti (es. fase tra zampa sinistra e destra del bipede ~0,5; quadrupede: trotto 0,5 diagonale, passo 0,25 laterale...), range di angoli articolari, ampiezza oscillazione verticale del bacino, rapporto lunghezza passo / altezza anca. Basso rischio, indipendente dalla morfologia (normalizzate per Fr e per lunghezze).

B. **Prior di moto avversariale (AMP, Peng et al. 2021 [M])**: un discriminatore valuta transizioni di stato e premia la somiglianza con un dataset di riferimento. Richiede **molti** dati e che il personaggio abbia (circa) la stessa morfologia del dato; con dati di un'altra specie, si rischia "mode collapse" verso pose impossibili. Possibile se i dati vengono prima ritargettati e ridotti a un sottospazio comune (es. solo angoli sagittali, bacino).

C. **Tracking DeepMimic** (Peng et al., 2018 [M]): ricompensa di inseguimento della posa di riferimento ad ogni istante. Funziona bene con riferimenti **fisicamente consistenti** (mocap su stesso scheletro). Con video ritargettato, il riferimento non e' dinamicamente fattibile e il tracking compete con l'equilibrio.

### 4.4 Evidenza in letteratura

- **Peng et al. 2020, "Learning Agile Robotic Locomotion Skills by Imitating Animals"** (RSS 2020): addestra un Laikago (quadrupede 18 DoF) a imitare **mocap di un cane** (andature e salti), con ritargeting e adattamento del dominio per il trasferimento sim-to-real [V: https://arxiv.org/abs/2004.00784v3 ; https://bair.berkeley.edu/blog/2020/04/03/laikago/ ]. Nota: i dati sono **mocap di studio**, non video, e la differenza morfologica cane/robot e' moderata. Questo e' il caso buono, non il nostro.
- **Peng et al. 2018, "SFV: Reinforcement Learning of Physical Skills from Videos"** (SIGGRAPH Asia): posa da video con HMR + RL tracking, su umani; copre locomozione, acrobazie, ritargeting a nuove morfologie tramite RL [V parziale: https://astro.paperswithcode.com/paper/sfv-reinforcement-learning-of-physical-skills ]. E' per **umani** con modelli 3D molto robusti, non per animali.
- **Chane-Sane et al., 2024, "Reinforcement Learning from Wild Animal Videos" (RLWAV)** [V: https://arxiv.org/html/2412.04273 ; progetto https://elliotchanesane31.github.io/RLWAV ]: invece di keypoint usa un **classificatore video** addestrato su 8.791 video selvatici (Animal Kingdom); la ricompensa e' il punteggio del classificatore su video renderizzati del robot; policy multi-skill (camminare, saltare, stare fermo) senza traiettorie di riferimento ne' reward specifici per skill; vincoli CaT (limiti di coppia, tempo di volo del piede). Importante per noi: **evita il problema della morfologia** perche' non confronta scheletri, ma e' "grossolano" (azioni, non andature precise), e richiede GPU.
- Altri lavori 2022-2025 su video di animali per locomozione (es. imitazione di cani da video, "animal video to robot" [M]) esistono ma non sono stati verificati in questa sessione; non citati.

## 5. Aiuta davvero? Quando si' e quando no

**Quando aiuta**
- Sample efficiency: un prior di andatura riduce la finestra di esplorazione e le soluzioni "stravaganti" (saltelli, strisciamenti) che RL trova su corpi a muscoli, soprattutto per **fasi** e **frequenze** corrette.
- Naturalezza: range articolari plausibili, oscillazione del bacino, sfasamenti.
- Verosimiglianza scientifica: i numeri di duty factor e frequenza sono difendibili ("derivati da misure su struzzi").

**Quando fa male**
- Gap morfologico grande (coda del teropode, collo, centro di massa avanzato): il tracking forza posture inaccessibili o inefficienti; il discriminatore AMP fa collassare su pose "da uccello".
- Rumore del 3D monoculare: il tracking di giunti rumorosi aggiunge jitter e frena l'apprendimento.
- Velocita' diverse: se il video e' a un Fr diverso da quello del training, il prior spinge verso andature sbagliate.
- Mismatch di massa e attuazione: muscoli simulati hanno limiti di forza; imitazione di un riferimento troppo veloce o troppo ampio non e' raggiungibile.

**Beneficio atteso per corpo**

| Corpo | Analoghi | Qualita' dati | Gap morfologico | Beneficio atteso |
|---|---|---|---|---|
| Bipede predatore 25 kg | struzzo, emu, casuario, seriema, tacchino | Buona (bipedi in vista laterale, letteratura biomeccanica ricca: duty factor, Fr) | Medio-alto (coda, busto, postura) | **Medio**: statistiche di fase/frequenza e range delle tre articolazioni principali; non tracking |
| Quadrupede 80 kg | maiale, tapiro, varano/tegu, coccodrilli | Media; analoghi eterogenei, sprawling poco rappresentato nei dataset | Alto (se sprawling vs eretto) | **Basso-medio**: statistiche di andatura per sotto-tipo (eretto vs sprawling) |
| Erbivoro 1000 kg | rinoceronte, ippopotamo, bisonte, elefante | Poche riprese ad alta velocita'; pelle spessa riduce la leggibilita' | Medio | **Basso**: la dinamica e' dominata da massa e Fr; usare soprattutto per andature a bassa velocita' e per la gamma di Fr |

## 6. Pipeline minima proposta

### 6.1 Cosa si puo' fare ora su CPU

1. **Acquisizione** (manuale): 5-10 clip licenziati/propri, vista laterale, camera ferma, 30-60 fps, risoluzione >= 1080p, con riferimento di scala. Per bipedi: struzzo/emu a passo, trotto e corsa; per quadrupedi/erbivori: passo e trotto.
2. **Annotazione e fine-tuning leggero**: 100-200 frame annotati a mano per specie con **DeepLabCut** (GUI) con lo scheletro "animale personalizzato" (anca, ginocchio, caviglia, metatarso/zampa, punta; spalla, gomito, polso per quadrupedi). Su CPU il training richiede ore; accettabile, in background.
3. **Inferenza** su tutti i frame. Output: CSV/HDF5 di DLC e un **JSON di keypoint** normalizzato nel nostro schema (`{frame, t, keypoints:{nome:[x,y,conf]}}`).
4. **Calcolo delle statistiche** in script Python (numpy/scipy): ricerca di eventi di appoggio/stacco, frequenza di passo (FFT del segnale del piede), duty factor per arto, sfasamento tra arti, range articolari (angoli planari nel piano sagittale), velocita' media dal moto del bacino scalata con riferimento metrico, Fr = v^2/(g h).
5. Output: un **JSON di statistiche per specie** e per Fr.

Formati: JSON/CSV per i keypoint; **BVH** solo se si ricostruisce un riferimento scheletrico (opzionale, non necessario per il solo approccio A). Per futuro Isaac Lab: i riferimenti ritargettati come **NPZ/JSON** con tempi, posizioni dei giunti e contatti.

### 6.2 Cosa richiede GPU

- Fine-tuning rapido (ViTPose-base/large) e inferenza su centinaia di clip.
- Ricostruzione 3D (SMAL/BITE/4D...): oltre ai vincoli di licenza, ottimizzazione per frame.
- Training RL con AMP/DeepMimic su larga scala (Isaac Lab).
- Eventuale approccio RLWAV (classificatore video).

### 6.3 Integrazione con il reward di andatura periodico

Il gym ha gia' un reward di fase periodica. Proposta di parametrizzazione (nomi indicativi; adattare ai nomi reali del codice):

- **Frequenza di passo**: f_target(Fr) = f_ref(Fr_campione) * sqrt(h_ref/h_creatura), dove f_ref e' interpolata da video dei vari Fr; il periodo T = 1/f.
- **Duty factor** beta(Fr) per ciascun arto: finestra di appoggio dentro il ciclo; il reward di contatto premia contatto durante la fase di appoggio e volo nella fase di volo (con margine +-0,05 di fase).
- **Sfasamento tra arti**: per il bipede, fase relativa 0,5; per quadrupedi, sfasamenti da video (diagonale/laterale), parametri del reward di fase per arto.
- **Range articolari**: soglie morbide (penalita' quadratica fuori range [theta_min, theta_max] per il 5-95 percentile dei dati normalizzati, ampliati del 10-15% per tolleranza e ritargeting).
- **Ampiezza oscillazione verticale del bacino** e **inclinazione del tronco**: penalita' se fuori banda (utile contro "corsa a ginocchia piegate").
- Il peso del termine "stat-based" deve essere basso (0,05-0,2 volte il reward di velocita') e **annullabile** per ablazione.

### 6.4 Test di accettazione

1. **Riproducibilita' delle statistiche**: su un clip noto (ad es. struzzo al passo a velocita' misurata col cronometro), la velocita' stimata entro +-15% e la frequenza di passo entro +-5% rispetto al conteggio manuale.
2. **Qualita' dei keypoint**: su 50 frame di test annotati a mano, PCK@0,1 (rispetto alla lunghezza del tronco) >= 0,85 su anca/ginocchio/caviglia; e >= 0,70 per i piedi.
3. **Contatti**: F1 >= 0,85 sugli eventi di appoggio rispetto all'annotazione manuale su 5 clip.
4. **Coerenza di Froude**: duty factor ricavati da clip a Fr differenti decrescono monotonicamente con Fr entro l'errore (piu' veloce = duty factor minore), come atteso.
5. **Gym**: con il nuovo reward parametrizzato, la policy per il bipede da 25 kg deve (a) raggiungere la velocita' obiettivo con frequenza di passo entro +-10% del target, (b) duty factor entro +-0,07, (c) rimanere nei range articolari per >= 95% dei passi, (d) non peggiorare il tasso di successo di locomozione stabile e il costo energetico (CoT) oltre +10% rispetto alla baseline senza prior; **ablazione obbligatoria** (reward di fase con parametri video vs parametri attuali) su >= 5 seed.
6. **Sample efficiency**: tempo (passi) per raggiungere la soglia di velocita' stabile non peggiore della baseline; il beneficio e' dichiarato solo se la differenza e' significativa (intervallo di confidenza al 95% su >= 5 seed non sovrapposto).
7. **Conformita'**: ogni clip ha scheda di provenienza e licenza; nessun modello a licenza non commerciale nel percorso di produzione.

## 7. Raccomandazioni e rischi

- Fare (1-2 settimane): riprese/clip licenziati, fine-tuning DLC su CPU, statistiche, parametrizzazione del reward; ablazione.
- Rimandare (post-GPU): AMP/DeepMimic con riferimenti ritargettati, 3D multi-vista.
- Non fare: SMAL/BITE nel percorso di produzione senza licenza MPG; download di YouTube per training commerciale.
- Rischio principale: confondere "statistica di un uccello" con "verita' sul teropode". Documentare sempre che sono **analoghi** e che i parametri sono ipotesi plausibili (anche con riferimento alla biomeccanica dei dinosauri: Fr/Alexander).
- Aperto da verificare: licenza reale dei pesi SuperAnimal; licenze di APT-36K, Animal Kingdom, Animal3D; stato corrente dei lavori BITE/4D-Animal/Ponymation.

## 8. Fonti (verificate in questa sessione)

- SuperAnimal (Nature Communications 2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880
- Record Zenodo con licenza "Modified MIT" non commerciale (relazione con SuperAnimal non confermata): https://zenodo.org/records/14016777/export/json
- AP-10K: https://github.com/superz678/ap-10k
- APT-36K: https://aitopics.org/doc/conferences:9C6C45BD
- Animal3D: https://arxiv.org/abs/2308.11737v2
- ViTPose++: https://arxiv.org/abs/2212.04246v2 ; scheda HF: https://huggingface.co/usyd-community/vitpose-plus-small
- SMAL: https://smal.is.tue.mpg.de/ ; licenza PS 1.0: https://is.mpg.de/ps/code/smal ; SMALR: https://ps.is.tuebingen.mpg.de/code/smalr-capturing-animal-shape-and-texture-from-images ; licenza SMAL+/AWOL: https://awol.is.tue.mpg.de/license.html ; 3D Menagerie: https://arxiv.org/pdf/1611.07700
- Peng et al. 2020: https://arxiv.org/abs/2004.00784v3 ; blog: https://bair.berkeley.edu/blog/2020/04/03/laikago/
- SFV: https://astro.paperswithcode.com/paper/sfv-reinforcement-learning-of-physical-skills
- RLWAV: https://arxiv.org/html/2412.04273 ; https://elliotchanesane31.github.io/RLWAV
