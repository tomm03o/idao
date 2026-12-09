# Modifiche alla Ender 3 (devono corrispondere a `config.py`)

Il simulatore assume esattamente queste modifiche. Se costruisci qualcosa di diverso,
cambia i valori in `config.py` e poi rifai la calibrazione.

## Meccanica
1. **Rimuovi l'hotend e l'estrusore.** Al loro posto, sul carrello X, monta una **slitta
   verticale a molla**: mini-guida MGN7/MGN9 da 50 mm, oppure due barre Ø3 con boccole.
   Valori nominali: molla di compressione a **0.6 N/mm**, **8 mm di corsa**, precarico
   ~0.05 N (`HolderConfig`). La forza sulla carta viene da quanto la Z scende sotto il punto
   di contatto.
2. **Morsetti utensile** coassiali alla slitta: pennello tondo n.6, tondo n.2, matita HB,
   fineliner 0.3. Montali tutti alla stessa altezza di punta con un blocchetto di riscontro.
   L'errore residuo è `length_offset` (si calibra; in addestramento viene randomizzato
   di ±0.08 mm).
3. **Finecorsa Z alzato di 10 mm** (spessore stampato). Senza questa modifica il firmware
   blocca Z<0 e l'utensile non riesce a premere sulla carta: è stato il primo bug trovato
   nel simulatore.

## Firmware (Marlin 2.1.x, `Configuration.h`)
```
#define EXTRUDERS 0                         // niente estrusore. Verifica che la tua versione lo compili
#define TEMP_SENSOR_0 0                     // e di conseguenza niente riscaldatori
#define TEMP_SENSOR_BED 0
#define Z_MIN_POS -8                        // la Z del G-code è l'altezza della punta, compressione fino a 8 mm
#define DEFAULT_MAX_FEEDRATE { 500, 500, 15, 25 }   // Z da 5 a 15 mm/s: ogni tratto fa 2 movimenti Z
#define DEFAULT_MAX_ACCELERATION { 500, 500, 200, 5000 }
//#define CLASSIC_JERK                      // junction deviation 0.013 mm, come nel simulatore
#define JUNCTION_DEVIATION_MM 0.013
```
Il cambio utensile `M6 T<n>` **non** sta nel firmware: `painterbot.hardware` lo espande sull'host
(si solleva, va in rastrelliera, `M0` per il cambio, poi riprende).

## Piano (coordinate in mm, origine al finecorsa)
| elemento | posizione | quote |
|---|---|---|
| carta 300 g/m² cold-press | angolo (8, 38), 160×160 | spessore 0.30 |
| 8 godet (mezze pastiglie) | colonne x=186 e x=208, righe y=190/168/146/124 | superficie colore 3.0, bordo 4.0, r=8 |
| vaschetta acqua | centro (197, 85), r=14 | fondo 1.0, livello acqua 4.0, bordo 6.0 |
| panno | centro (197, 48), r=14 | 2.0 |
| rastrelliera utensili | y=228, x=20/60/100/140 | — |

Ordine dei pigmenti nei godet: hansa yellow, cadmium red, quinacridone rose, french ultramarine,
cerulean blue, phthalo green, burnt umber, indian red.

## Note fisiche
* L'Ender 3 muove la carta sull'asse Y. Per i film d'acqua sottili (<0.3 mm) l'accelerazione
  di 500 mm/s² è trascurabile rispetto alla viscosità, quindi non è modellata. Le pozze
  profonde invece si spostano: evitale, oppure riduci `M204` durante la lavatura.
* La mesh del piatto (5×5) va misurata a mano toccando la carta con la matita ed è passata a
  `StrokeCompiler(bed_mesh=...)`. Senza mesh la pressione cambia di ±0.1 mm lungo il foglio,
  e il simulatore riproduce anche questo.
