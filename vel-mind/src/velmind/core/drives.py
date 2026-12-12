"""Pulsioni innate di riproduzione e cura, come piacere aggiuntivo del nucleo.

Il problema (misurato, primi principi). Nel mondo Vel il piacere è la sola
riduzione dello scarto omeostatico (energia, sale, integrità, temperatura:
``VelWorld.drive_discomfort``). Accoppiarsi COSTA energia (-0,05 / -0,03),
richiede consenso reciproco entro 12 tick fra due adulti adiacenti di sesso
opposto, e i figli arrivano giorni dopo, oltre l'orizzonte di sconto. Un agente
che massimizza piacere meno dolore NON si riprodurrà mai: in 150 giorni di
pilot, sia il nucleo che apprende sia quello congelato hanno fatto 1 nascita su
24 fondatori, e la popolazione si estingue per vecchiaia e fame. Nessun
algoritmo di apprendimento sistema una ricompensa che non contiene ciò che
serve: negli animali la riproduzione e la cura della prole sono pulsioni
innate (selezionate dall'evoluzione), non scoperte individuali.

Qui le pulsioni sono lette dall'interocezione, non dalla verità di terreno:

* **concepimento**: ``intero[repro]`` passa da 0,5 (pronto) a 0,25 (pausa) o
  1,0 (gravida). Lo vedono ENTRAMBI i partner (la pausa scatta per tutti e due);
* **nascita**: ``intero[repro]`` scende da 1,0 (la madre ha partorito);
* **cura**: l'esito di ``intent/feed`` riporta l'energia ceduta alla larva.

Ogni pulsione è un piacere scalare dichiarato nel manifest; l'ablazione è
``CoreConfig.drives = None``. Collocazione giusta a regime: nel mondo, come
termine di ``pleasure`` pesato da un gene (``w_pleasure_mate``), così che
l'evoluzione ne regoli l'intensità; finché il mondo non lo fa sta qui.
Taratura di default: il dolore medio misurato è ~0,62 per tick (pleasure ~0,05),
un concepimento vale ~16 tick di dolore, la cura ~5 per unità di energia ceduta
(con ``larva_feed_rate`` 0,04: 0,2 per tick, quanto un buon pasto).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..schema import Observation


@dataclass
class DriveConfig:
    repro_key: str = "repro"
    conceive: float = 10.0
    birth: float = 10.0
    care_intent: str = "intent/feed"
    care_detail: str = "amount"
    care_per_energy: float = 5.0
    # la cura conta solo verso questo stadio: vel-world oggi accetta ``feed`` verso
    # qualunque Vel, e due adulti che si nutrono a vicenda incasserebbero il piacere
    # perdendo solo il 10% dell'energia scambiata (exploit misurato nel primo smoke)
    care_stage: str | None = "stage/larva"
    ready: float = 0.5
    pregnant: float = 1.0


def drive_reward(cfg: DriveConfig, prev_repro: float | None, obs: Observation,
                 target_stage: str | None = None) -> tuple[float, float | None, dict[str, float]]:
    """Piacere innato di questo tick, nuovo valore di ``repro`` e conteggi degli eventi.
    ``target_stage``: stadio del bersaglio dell'azione in corso (dalla percezione alla decisione)."""
    r = 0.0
    ev: dict[str, float] = {}
    cur_v: Any = (obs.intero or {}).get(cfg.repro_key)
    cur = float(cur_v) if isinstance(cur_v, (int, float)) else None
    if cur is not None and prev_repro is not None:
        if abs(prev_repro - cfg.ready) < 1e-6 and cur != prev_repro and abs(cur - cfg.ready) > 1e-6:
            r += cfg.conceive
            ev["conceptions"] = 1.0
        elif abs(prev_repro - cfg.pregnant) < 1e-6 and cur < cfg.pregnant - 1e-6:
            r += cfg.birth
            ev["births"] = 1.0
    lr = obs.last_result
    stage_ok = cfg.care_stage is None or target_stage == cfg.care_stage
    if cfg.care_per_energy and stage_ok and lr is not None and lr.success and lr.intent == cfg.care_intent:
        amt = lr.detail.get(cfg.care_detail, 0.0) if lr.detail else 0.0
        if isinstance(amt, (int, float)) and amt > 0:
            r += cfg.care_per_energy * float(amt)
            ev["care_energy"] = float(amt)
    return r, cur, ev
