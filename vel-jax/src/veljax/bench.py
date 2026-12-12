"""Velocità del mondo JAX con la politica scriptata: mondi-giorno/s e decisioni/s.

    python -m veljax.bench --batch 64 --days 4 --cap 256 [--asym] [--require gpu|tpu]

Costruisce `--distinct` mondi diversi con vel-world (lento: ~1 s l'uno) e li
replica fino a `--batch`; il primo blocco di giorni include la compilazione ed
è escluso dalla misura.
"""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from vel.config import WorldConfig

from . import statics as S
from .asym import AsymConfig, apply_to_statics
from .rollout import make_runner


def require_device(kind: str | None) -> str:
    dev = jax.devices()[0]
    desc = f"{dev.platform}:{getattr(dev, 'device_kind', '?')} x{jax.device_count()}"
    if kind and dev.platform != kind:
        raise SystemExit(f"ERRORE: richiesto {kind}, JAX vede {desc}. Interrompo per non girare in silenzio sulla CPU.")
    return desc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--distinct", type=int, default=4)
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--asym", action="store_true")
    ap.add_argument("--require", choices=["gpu", "tpu", "cpu"], default=None)
    a = ap.parse_args(argv)
    desc = require_device(a.require)
    cfg = WorldConfig().replace(**{"species.max_population": a.cap})
    asym = AsymConfig.asymmetric() if a.asym else None
    t = time.time()
    st, s = S.build_batch(cfg, list(range(a.distinct)), 4 * a.days + 2)
    reps = -(-a.batch // a.distinct)
    st, s = jax.tree.map(lambda z: jnp.concatenate([z] * reps)[: a.batch], (st, s))
    if asym:
        st, s = jax.vmap(lambda u, v: apply_to_statics(asym, u, v))(st, s)
    build_s = time.time() - t
    run = make_runner(cfg, asym=asym)
    keys = jax.random.split(jax.random.PRNGKey(0), a.batch)
    t = time.time()
    s, keys, summ = run(st, s, keys, 0, a.days)
    jax.block_until_ready(summ)
    compile_s = time.time() - t
    t = time.time()
    s, keys, summ = run(st, s, keys, 64 * a.days, 2 * a.days)
    jax.block_until_ready(summ)
    dt = time.time() - t
    alive = float(np.asarray(summ.alive).mean())
    wd = a.batch * 2 * a.days / dt
    out = dict(device=desc, batch=a.batch, cap=a.cap, asym=a.asym, build_s=round(build_s, 1),
               compile_s=round(compile_s, 1), world_days_per_s=round(wd, 2),
               ticks_per_s=round(wd * 64, 1), mean_alive=round(alive, 1),
               decisions_per_s=round(wd * 16 * alive, 1))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
