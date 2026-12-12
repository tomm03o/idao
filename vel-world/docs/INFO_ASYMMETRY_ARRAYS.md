# Asimmetria informativa: forma array per il porting JAX

Riferimento: `vel/world.py` (cicli per agente), test in `tests/test_world.py`. Qui la forma senza cicli.

## (a) Depositi nascosti
- Stato: `cache_food[n,n]`, `cache_salt[n,n]` e tabella a K fisso, `K = max(1, round(1.2*n*n/1e4))`: `pos[K,2]`, `kind[K]`, `stock0[K]`, `expire[K]`.
- Rifornimento giornaliero (`tick % 64 == 0`): le righe con `expire <= tick` azzerano la loro cella e vengono riscritte con posizione/kind dalla tabella precalcolata per seed (`fold_in(chiave_info, contatore)`). La chiave e' DEDICATA, non condivisa con la dinamica: stesso seed = stessi depositi tra ablazioni (testato).
- Raggio per agente: `r_i = where(g >= 0.5, 2 + 14*(g-0.5)/0.5, 0)`, `g = genoma[:, range_chem]`.
- Percezione: `mask[N,K] = ((dist[N,K] <= r_i) | (dist == 0)) & (stock > 0.05)`; concetti `resource/cache_food`, `resource/cache_salt`, magnitudine `stock/stock0`.
- `eat`: se `cache_food[y,x] > 0.05`: `amt = min(0.15, stock)`, energia `+0.9*amt` (prima di carne, pianta, alga). `take_salt`: se `cache_salt[y,x] > 0.02` prende `min(salt_rate, stock)`, sale `+0.8*take`, prima del sale normale.

## (b) Sentinelle
- Raggio per agente: `s_i = where(g >= 0.5, 5 + 11*(g-0.5)/0.5, 2.5)`, `g = genoma[:, range_light]`.
- Visibilita' del predatore: `mask[N,P] = dist[N,P] <= s_i` (al posto di `range_vibration`). Interruttore spento: `s_i = range_vibration_i`.

## (c) Accerchiamento
- Prede piccole: il cacciatore nella cella della preda, un solo vincitore per cella, `p = min(0.9, 0.35*forza)`.
- Prede grandi: `d[H,L]` Chebyshev, `j = argmin`, valido se `d <= 2`. Per preda: `n = segment_sum(1)`, `s = segment_sum(forza)`, `cell_id = y*n_griglia + x`; celle distinte >= 2 <=> `segment_max(cell_id) != segment_min(cell_id)`.
  `successo = (n >= 2) & distinti & (u < min(0.85, 0.12*s))`, `u` uniforme per preda.
- Modo `colocated`: reach 0 e niente vincolo dei distinti. I grandi erbivori non contano i Vel adulti nella minaccia (`ecology.large_herbivore_flees_vel`).

## (d) Cura ai parenti
- `parents[N,2]` (madre, padre; -1 se ignoto), padre salvato alla gravidanza (`partner_id[f]`).
- `kin[N,N] = (aid[:,None] == parents[None,:,0]) | (aid[:,None] == parents[None,:,1]) | trasposta | OR_{a,b} (parents[:,None,a] == parents[None,:,b]) & (parents >= 0)`.
- `feed` valido se il bersaglio e' una larva e `kin[s,o]`; altrimenti `success=False` con `detail.not_kin` / `not_larva`.

## Interfaccia
`ground_truth.per_agent`: `referent_sensed`, `cache_radius`, `sentinel_radius`; percetti `entity/vel` con `attrs.kin`; seed: `cli.seed_everything` (random, numpy, torch).
