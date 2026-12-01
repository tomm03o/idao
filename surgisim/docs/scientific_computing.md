# Scientific computing: verification, hypothesis tests, uncertainty

This document records the numerical studies behind `surgisim`, with the
exact scripts that reproduce them and the result files they write. The
standard throughout: a simulator is trusted only as far as it has been
verified (solves its equations correctly), and its parameters only as far as
they have been validated (match measurements). Where neither holds, the
numbers say so.

## 1. Verification of the RL simulator's tissue mechanics (MuJoCo flex)

**Question.** The reinforcement-learning environment uses MuJoCo 2-D flex
shells (`elastic2d="both"`, discrete integrator) for the tissue flap. Does
its bending response match continuum mechanics?

**Benchmark.** Self-weighted clamped strip (cantilever), free length 70 mm.
Reference: the geometrically exact elastica with distributed load, solved as
a boundary-value problem (`surgisim/verification/cantilever.py`); it
reduces to `wL^4/8D` at small deflection (tested to 0.1 %). MuJoCo side: two
root rows pinned (one pinned row is a hinge, not a clamp; that mistake alone
makes the strip hang vertically), released and damped to static equilibrium.

| E (kPa) | t (mm) | regime | ratio MuJoCo / elastica at grid spacing 10 / 7 / 5 / 3.5 mm | extrapolated h → 0 |
|---|---|---|---|---|
| 1000 | 8 | small deflection | 1.555 / 1.424 / 1.344 / 1.284 | ≈ 1.17 (order ≈ 1.2) |
| 200 | 4 | large deflection | 1.154 / 1.119 / 1.095 / 1.076 | ≈ 1.03 |
| 60 | 8 | large deflection | 1.183 / 1.143 / 1.117 / 1.096 | ≈ 1.04 |

Data: `results/verification/flex_cantilever.json`.

**Findings.**
* The flex shell is too compliant in bending. At the 10 mm grid used by the
  RL environment the error is +15–18 % in the tissue regime (soft, large
  deflection) and +55 % in the stiff, small-deflection regime.
* Refinement converges slowly (order ~1), and in the small-deflection regime
  a residual bias of about +17 % remains at h → 0. That points to the discrete
  bending energy itself, not only to resolution.
* Consequence: policies trained in the environment see tissue that sags
  10–20 % more than the continuum model with the same parameters. This is a
  systematic, measurable sim-to-real term. It must be either corrected
  (calibrate an effective bending modulus per regime) or absorbed by
  calibrating the simulator directly to phantom trajectories, not to
  material constants.

## 2. Nonlinear finite elements (reference solver)

`surgisim/fem/hyperelastic.py`: total-Lagrangian, quasi-static, trilinear
hexahedra with 2×2×2 Gauss points. Element residuals and tangents come from
automatic differentiation of the element energy (`torch.func`, vectorised
over elements). Newton–Raphson with energy backtracking, displacement load
stepping, Dirichlet conditions by elimination, sparse direct solves.
Materials: decoupled neo-Hookean and Demiray (isotropic exponential) with
per-element parameters, so layered tissue (capsule over parenchyma) is
supported.

**Verification.**
* Homogeneous uniaxial tension (λ = 1.3) against an independent
  semi-analytical solution (lateral stretch from the stress-free condition):
  relative error 1e-13 (neo-Hookean) and 9e-11 (Demiray, b = 5); Newton
  converges in 3 iterations per load step, i.e. quadratically (consistent
  tangent). Regression-tested in `tests/test_tissue.py`.
* Bonded rigid flat punch at small depth against Sneddon's half-space
  solution `F = 2aEδ/(1−ν²)` (the bonded correction is < 1 % at ν = 0.45):
  the FE force is within +2 % to +9 % over the meshes and domain sizes tried
  (`scripts/indentation_study.py` setup). Convergence is non-monotone
  because the circular punch edge is a staircase on a Cartesian mesh and the
  edge stress is singular. Studies below therefore report ratios computed on
  the **same mesh**, which cancels this bias.
* Known limitation: full integration locks volumetrically as ν → 0.5, so
  ν = 0.45 is used. A mixed (u–p) or F-bar formulation is the next step for
  truly incompressible tissue.

## 3. Why do liver moduli disagree by 87×? Two hypotheses, both rejected

The parameter database holds four liver modulus measurements whose
Young's-modulus equivalents span 3.1 kPa (dynamic indentation, porcine in
vivo) to 270 kPa (static indentation, human in vivo, Carter 2001), with
elastography in between (`python -m surgisim.validation`).

**H1: strain stiffening plus indentation depth.** Deep indentation of an
exponentially stiffening tissue, analysed with a linear (Sneddon) formula,
over-reports the modulus. Flat punch (a = 2.5 mm), Demiray parenchyma
anchored at E0 = 3.5 kPa, ν = 0.45. Data: `results/fem/indentation_study.json`.

| Demiray b | uniaxial secant(25 %) / E0 | apparent / small-depth modulus at δ/a = 0.2 / 0.4 / 0.6 / 0.8 |
|---|---|---|
| 0 | 0.81 | 1.00 / 1.00 / 1.00 / 1.00 |
| 2 | 1.07 | 1.02 / 1.06 / 1.13 / 1.21 |
| 5 | 1.56 | 1.04 / 1.14 / 1.28 / 1.45 |
| 10 | 2.60 | 1.08 / 1.26 / 1.49 / 1.78 |
| 20 | 4.97 | 1.14 / 1.45 / 1.85 / 2.36 |

Even with extreme stiffening (b = 20) and indentation to 80 % of the punch
radius, the inflation is 2.4×. **Rejected as the main explanation.**

**H2: Glisson's capsule.** A thin, stiff collagenous capsule stiffens
indentation. Capsule thickness from Llewellyn et al. 2023
(doi:10.1016/j.jhepr.2023.100760): 70 µm healthy, 232 µm cirrhotic. Capsule
modulus unknown, swept over 1–30 MPa. Data: `results/fem/capsule_study.json`.

| capsule | 1 MPa | 10 MPa | 30 MPa |
|---|---|---|---|
| 70 µm, δ/a = 0.05 / 0.3 | 1.33 / 1.34 | 2.00 / 2.07 | 2.63 / 2.73 |
| 232 µm, δ/a = 0.05 / 0.3 | 1.79 / 1.75 | 3.16 / 3.14 | 4.17 / not converged* |

(apparent modulus with capsule / without capsule, same mesh). The thin
layer uses hexahedra with an in-plane aspect ratio of about 9, which
over-stiffens its bending, so these are **upper bounds**. Even so the effect
is at most about 4×, and about 10× combined with H1. **Rejected as a
sufficient explanation.**
\*The Newton residual stalled at 1.7e-8 against a 1e-8 tolerance; the step
is near-converged but reported as not converged.

**Conclusion.** Neither strain stiffening nor the capsule closes a 50–80×
gap. The most likely reading is that the literature values are not the same
quantity: different definitions of "elastic modulus" (tangent of an
exponential law at a reference stress, storage modulus, small-strain shear
wave modulus), in vivo perfusion versus ex vivo, and probe-specific boundary
conditions. Practical consequence: **no amount of literature reading yields
a usable liver stiffness for a grasp-and-retract simulator**. Only
measurements made with the startup's own instruments, on the same specimens,
under the task's own strain and rate, will.

## 4. Designing the bench experiment (Bayesian calibration)

`surgisim/uq/calibration.py`. The punch force scales exactly with E0 for
fixed ν and b, so one FEM table φ(δ/a, b) gives a forward model fast enough
for MCMC (adaptive Metropolis, Haario et al. 2001). Multiplicative Gaussian
error and weakly informative priors. Synthetic experiments: truth E0 = 4 kPa,
b = 8, 5 % noise, 12 load points, 4 replicates per design. Data:
`results/fem/calibration_design.json`.

| max indentation δ/a | E0 90 % width (relative) | b 90 % width | corr(log E0, b) |
|---|---|---|---|
| 0.1 | 6 % | 17.7 | −0.27 |
| 0.2 | 7 % | 15.1 | −0.60 |
| 0.4 | 10 % | 10.0 | −0.80 |
| 0.8 | 11 % | 4.7 | −0.85 |

Truth was inside every 90 % interval. **Design rule:** indentation alone
identifies the small-strain modulus well but barely identifies the
nonlinearity, and the two trade off against each other. The rig must combine
indentation with uniaxial tension on the same specimens: the uniaxial secant
modulus at 25 % strain goes from 1.6× to 5.0× E0 across b = 5…20, so it is far
more informative about b.

## 5. Global sensitivity of the task (Morris screening)

`scripts/sensitivity.py` with `surgisim/uq/morris.py` (tested on a known
function: linear factors are recovered exactly and the nonlinear factor is
flagged by σ > 0). Setup: 16 factors swept over the 2nd–98th percentile of
their database priors, scripted expert with shield, fixed random seed
(common random numbers), r = 8 trajectories, 136 complete 12 s episodes.
Full tables are in `results/sensitivity/morris.md`.

| outcome | most influential (μ*) | negligible within priors |
|---|---|---|
| task success / exposure | bundle thickness, tissue modulus, tear force | Poisson ratio, Prony g, Ogden α, jaw friction |
| peak grasp tension (0.3–2.4 N) | modulus (μ* 1.1 N), thickness (0.7 N), ventilation rate (0.27 N), tear force | Prony g, Poisson ratio |
| slip risk (T / 2μF, 0.06–0.55) | modulus (0.23), jaw friction (0.20), thickness (0.15) | motion parameters |

**All failures (20 of 136 runs, 15 %) are tears** on tissue whose tear force
is at the low end of the prior (1.7 N). A sustained tension of about 1.5 N
exceeds the endurance level (60 % of the tear force), and traction fatigue
then tears the bite. The shield's tension limit (2.4 N, derived from the
population median) does not protect such tissue. The tear force is therefore
both the parameter the outcome depends on most and the one the safety
layer most needs per patient or tissue.

**Bench priority derived from the screening:** (1) tear force per bite and
its fatigue behaviour (pull-out rig); (2) modulus and thickness of the
retracted bundle (uniaxial tests, CT); (3) jaw–tissue friction. Ogden α,
Prony parameters and the Poisson ratio can stay as population priors for
this task. Caveats: r = 8 gives wide confidence intervals (bootstrap ±95 %
in the tables); the expert never injured tissue or caused bleeding at the
fixed seed, so those outputs carry no information here.

## Reproduce

```bash
python -m surgisim.verification.cantilever        # ~1 min
python scripts/indentation_study.py               # ~15 min on 4 cores
python scripts/capsule_study.py                   # ~25 min
python scripts/calibration_design.py              # ~2 min
python scripts/sensitivity.py --r 8 --workers 4   # ~10 min
```
