"""Cross-checks of the parameter database against itself and the models.

The point is not to make the numbers agree, it is to make disagreement
visible.  Each check returns ``ok``, ``inconsistent`` or ``unverified`` with
the numbers behind it; ``python -m surgisim.validation`` prints the report.
Every ``inconsistent`` line is a bench experiment worth doing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import ParameterDatabase, load_database
from .tissue.constitutive import Ogden, secant_modulus
from .tissue.damage import BARRIE_2018_OUTCOMES, GraspInjuryParams, barrie_admissible_parameters, predicts_injury


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | inconsistent | unverified
    detail: str


def check_liver_moduli(db: ParameterDatabase) -> Check:
    """Same organ, four methods: report the spread as Young's-modulus equivalents."""
    shear = db["liver.small_strain_shear_modulus_pa"].dist.args["median"]
    storage = db["liver.storage_modulus_pa"].dist.args["mean"]
    te = db["liver.transient_elastography_healthy_kpa"].dist.args["median"] * 1e3
    indent = db["liver.indentation_modulus_human_pa"].dist.args["median"]
    e_values = {
        "SSI shear x3 (Bernal 2016, porcine ex vivo)": 3.0 * shear,
        "dynamic indentation storage (DeWall 2012, porcine in vivo)": storage,
        "transient elastography (clinical healthy prior)": te,
        "static indentation (Carter 2001, human in vivo)": indent,
    }
    ratio = max(e_values.values()) / min(e_values.values())
    detail = "; ".join(f"{k}: {v / 1e3:.1f} kPa" for k, v in e_values.items()) + f"; max/min = {ratio:.0f}x"
    return Check("liver modulus across methods", "inconsistent" if ratio > 10 else "ok", detail)


def check_liver_nonlinearity(db: ParameterDatabase) -> Check:
    lo = db["liver.ogden_alpha"].dist.args["low"]
    hi = db["liver.ogden_alpha"].dist.args["high"]
    te = db["liver.transient_elastography_healthy_kpa"].dist.args["median"] * 1e3
    qf = np.mean([db["latent.lsm_quasistatic_factor"].dist.args[k] for k in ("low", "high")])
    e0 = te * qf
    target = db["liver.indentation_modulus_human_pa"].dist.args["median"]
    sec = [secant_modulus(Ogden.from_initial_modulus(e0, a), 0.25) for a in (lo, hi)]
    needed = None
    for a in np.linspace(2, 60, 581):
        if secant_modulus(Ogden.from_initial_modulus(e0, a), 0.25) >= target:
            needed = float(a)
            break
    status = "ok" if sec[0] <= target <= sec[1] else "inconsistent"
    tail = f"alpha ~{needed:.0f}" if needed is not None else "alpha > 60"
    return Check(
        "liver Ogden alpha vs large-strain data",
        status,
        f"E0={e0 / 1e3:.1f} kPa, alpha {lo:g}-{hi:g} -> secant(25%) {sec[0] / 1e3:.1f}-{sec[1] / 1e3:.1f} kPa; "
        f"Carter 2001 ~{target / 1e3:.0f} kPa would need {tail}",
    )


def check_grasp_model() -> Check:
    p = GraspInjuryParams()
    wrong = [(f, t) for f, t, inj in BARRIE_2018_OUTCOMES if predicts_injury(p, f, t) != inj]
    s = barrie_admissible_parameters()
    detail = (
        f"default (F_th={p.threshold_force_n}, F_ref={p.reference_impulse_n_s}) misclassifies {len(wrong)} of "
        f"{len(BARRIE_2018_OUTCOMES)} outcomes; admissible F_th {s[:, 0].min():.1f}-{s[:, 0].max():.1f} N, "
        f"F_ref {s[:, 1].min():.0f}-{s[:, 1].max():.0f} N*s (colon, porcine, one instrument)"
    )
    return Check("grasp injury model vs Barrie 2018", "ok" if not wrong else "inconsistent", detail)


def check_unverified_sources(db: ParameterDatabase) -> Check:
    missing = sorted({e.source for e in db.entries.values() if e.source and not db.sources[e.source].get("doi")})
    n_assump = len(db.by_status("assumption"))
    return Check(
        "provenance",
        "unverified" if missing or n_assump else "ok",
        f"{n_assump} of {len(db.entries)} parameters are assumptions; sources without verified DOI: {', '.join(missing) or 'none'}",
    )


def run_checks(db: ParameterDatabase | None = None) -> list[Check]:
    db = db or load_database()
    return [check_liver_moduli(db), check_liver_nonlinearity(db), check_grasp_model(), check_unverified_sources(db)]


if __name__ == "__main__":
    for c in run_checks():
        print(f"[{c.status.upper():12s}] {c.name}: {c.detail}")
