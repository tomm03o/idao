# Arena e agenti allenatori

> **📍 In breve**: `primeva_arena` è la palestra cognitiva ed evolutiva. Uno scenario JSON entra, le metriche JSON escono, i semi girano in parallelo. È l'interfaccia con cui io e gli agenti allenatori (Sonnet, Haiku) facciamo esperimenti su ecologia, apprendimento ed evoluzione **cambiando solo dati**.

## 1. Uso

```bash
./build/primeva_arena run data/arenas/badlands_metapop.json --seeds 4 --jobs 2 --days 30 --out out/arena/x
```

Uscite in `out/arena/x/`:
- `metrics.json`: per ogni metrica la media, la deviazione standard e il valore di ogni seme;
- `timeseries_<seme>.csv`: una riga per giorno con popolazioni, cacce, nascite, generazioni, eterozigosi, carico genetico, attenzione, paura appresa, legami per tipo, trasmissioni culturali, media di ogni tratto genetico e frazione che conosce ogni tecnica;
- `lives_<seme>.csv`: una riga per ogni morte della specie osservata (generazione, età, figli, figli arrivati a maturità, tratti). Serve per l'analisi della selezione.

## 2. Lo scenario

| Sezione | Chiavi |
|---|---|
| `world` | `size_m`, `water_points`, `vegetation_density` (produttività e copertura), `regrow_per_s` |
| `ecology` | `reproduction`, `immigrants_per_group_day` (flusso genico e salvataggio demografico), `max_population_factor` (capacità portante), `dispersal_rate`, `kin_avoidance`, `trait_costs` (controllo "senza costi"), `mutation_rate`, `replace_dead` |
| `learning` | `learning`, `social`, `eta_mastery`, `alpha0`, `beta_explore`, `temperature0`, `switch_margin`, `fidelity`, `discovery_scale`, `owner_reward_weight` |
| `populations[]` | `species`, `groups`, `size`, `ring_m`, `phase` |
| `species_overrides` | `{specie: {clutch, maturation_days, parental_care}}` |
| `technique_overrides` | `{tecnica: {base_weight, difficulty, risk, discover_p, min_tier, instinct_gate{}}}` |
| `owners[]` | `species`, `group_index`, `trainer` (`capture` o `hunt`), `command`, `initial_bond` |
| `watch` | la specie di cui si raccolgono le statistiche individuali ed evolutive |

## 3. Metriche principali

- **Ecologia**: popolazione media, giorno di estinzione per specie, uccisioni al giorno (seconda metà), successo di caccia.
- **Vita**: nascite, sopravvivenza giovanile, generazione massima, successo riproduttivo lungo la vita (LRS = figli arrivati a maturità).
- **Evoluzione**: per ogni tratto, il valore iniziale e finale, la **risposta in deviazioni standard genetiche** e il **differenziale di selezione standardizzato** S = cov(w, z)/σ_z (Lande & Arnold 1983) con fitness relativa w = LRS/LRS medio; poi eterozigosi, carico genetico espresso, nascite da consanguinei, immigrati.
- **Mente**: conoscenza finale di ogni tecnica, trasmissioni (verticale, orizzontale, obliqua, dal padrone), legami medi per tipo, paura appresa, slot di attenzione, riflessi di dolore.

## 4. Protocollo degli agenti allenatori

1. **Cosa possono toccare**: solo *dati*, cioè nuovi scenari `data/arenas/trainer*_*.json` con override. Codice, test e git restano al lead engineer; le proposte di codice vanno scritte nel rapporto.
2. **Rigore**: almeno 3 semi; un effetto si accetta solo se è coerente tra i semi (media ± sd). Un fattore alla volta, con un controllo.
3. **Risorse**: CPU condivisa, quindi `--jobs 1` mentre girano gli addestramenti motori e un budget di run dichiarato.
4. **Plausibilità**: ogni modifica si motiva con un principio (ecologia, etologia, genetica). Il revisore etologico (Haiku) controlla i risultati e cerca reward hacking.
5. **Rapporto**: `docs/research/1x_allenatore_*.md` con la tabella delle run, la diagnosi, la configurazione accettata e le proposte di codice.

## 5. Scenari forniti

| Scenario | Scopo |
|---|---|
| `badlands_closed` | sistema chiuso: mostra il ciclo boom-bust (Gause) |
| `badlands_metapop` | stessa comunità inserita in una metapopolazione (immigrazione bassa, capacità portante 1,5×) |
| `badlands_evolution` | 60 giorni di selezione naturale sul genoma del Pallidrake |
| `badlands_evolution_nocost` | controllo senza costi dei tratti: atteso gonfiamento dei tratti costosi |
| `tamed_capture` | un branco addestrato alla cattura da un padrone |
