# surgisim

Diagnostics-conditioned soft-tissue simulation, shielded reinforcement
learning and LLM task planning for **autonomous surgical sub-tasks on
phantoms and ex vivo tissue**.

> **Research use only.** Nothing in this repository is a medical device or
> may be used on people or live animals. Autonomous operation on patients
> needs a regulated device (EU MDR 2017/745 class IIb/III, ISO 13485,
> IEC 62304, clinical investigation) and a surgical team. This code exists
> to build and validate the data, simulation and autonomy stack that comes
> before any of that.

## What it does

```
 pre-op work-up ──► latent patient model ──► virtual patient (tissue, haemostasis, motion)
 (LSM, CAP, labs,     exact Gaussian            │  every value tagged observed / posterior /
  vitals, imaging)    conditioning               │  prior / assumption
                                                 ▼
                     MuJoCo scene: SO-ARM100 + deformable flap on a moving organ bed
                                                 │
            ┌──────────────── safety supervisor (shield) ────────────────┐
            │ workspace · injury-budget grip cap · tension compliance ·   │
            │ motion-event following · occlusion halt → replan            │
            └──────▲───────────────────────▲───────────────────────▲──────┘
                   │                       │                       │
           SAC policy (RL)        skill library (scripted)   task planner
           seeded with demos      approach/grasp/retract/    Claude (structured outputs)
                                  hold/suction/...           or rule-based baseline
```

* **Tissue mechanics** (`surgisim/tissue`): Ogden / neo-Hookean / Fung laws,
  quasi-linear viscoelasticity with an exact recursive Prony update, Ogden
  and Fung fitting with stability constraints (this is where bench data
  enters), and the bridge to the linear flex solver: secant modulus at the
  task's operating strain times the Prony storage ratio, and a
  stiffness-proportional damping with the same loss tangent.
* **Injury models**: a threshold force-time model of grasp injury whose
  admissible parameter set is derived from the full outcome table of Barrie
  et al. 2018 (a pure force-time product cannot reproduce that table), and a
  tension tear model with traction fatigue.
* **Physiology** (`surgisim/physiology`): Lujan respiratory waveform with
  cycle-to-cycle variability, cardiac pulsation and cough events; orifice-flow
  haemorrhage with haemostasis time constant from platelet count
  (Harker–Slichter) and INR, pooled-blood occlusion of the camera, suction.
* **Patients** (`surgisim/patient`): latent factors
  (fibrosis, steatosis, coagulopathy) with exact posterior conditioning on any
  subset of the work-up; unobserved values are drawn from the posterior
  predictive (a stiff liver with no blood test shifts platelets and INR toward
  cirrhosis). A synthetic population with realistic missingness drives
  training-time domain randomisation.
* **Environment** (`surgisim/envs/retraction.py`): Gymnasium task: grasp the
  free edge of a flap, fold it back to expose a target, and hold through
  breathing without crushing, slipping, tearing or causing bleeding.
  Observations are only what a real system senses (proprioception, jaw force
  command, grasp tension, noisy and occludable tissue keypoints, occlusion,
  shield flags).
* **Safety supervisor** (`surgisim/safety`): uses no simulator ground truth.
* **Planner** (`surgisim/planner`): Claude chooses skills and parameters
  under a safety envelope computed from what is knowable; plans are validated,
  violations are sent back for one repair round, then clamped; time spent
  planning is played back in the simulator as hold time.
* **Validation report** (`python -m surgisim.validation`): cross-checks the
  parameter database and prints where the literature disagrees with itself.

## Current status — what is real and what is not

| | status |
|---|---|
| Simulator, injury, bleeding and motion models, patient sampler, shield, skills, planner, training and benchmark pipelines | implemented, tested (`pytest`: 36 tests) |
| Parameters | 64 total: 6 literature, 5 clinical reference, 4 derived, **49 assumptions** (`data/parameters.yaml`, each with a note on how to measure it) |
| Known contradictions in the literature priors | liver modulus spans **87×** across methods; the large-strain liver nonlinearity cannot be reconciled with elastography with a plausible Ogden α (`surgisim.validation`) |
| Claude planner | unit-tested against a fake client; **not run live here** (no API credentials in this environment) |
| Hardware | none yet: the SO-ARM100 exists only in simulation; no servo driver, no camera pipeline |
| Perception | state-based keypoints with noise/occlusion, not images |
| Grasp | constraint-based bite with friction-limited slip, not jaw-contact mechanics |
| Not modelled | adhesions, cutting/dissection, suturing, insufflation, tissue heating |

## Quickstart

```bash
pip install -e ".[rl,llm,dev]"
pytest                                   # 36 tests, ~15 s
python -m surgisim.validation            # literature consistency report

# RL: SAC seeded with scripted demonstrations, held-out evaluation every 25k steps
python scripts/train_sac.py --organ colon --steps 200000 --out runs/sac_colon

# benchmark controllers on identical virtual patients and stress scenarios
python scripts/benchmark.py --episodes 10 --sac runs/sac_colon/best_model.zip --out results/benchmark_colon

# Claude planner (needs ANTHROPIC_API_KEY or an `ant auth login` profile)
python scripts/benchmark.py --controllers claude,rules --episodes 5 --out results/planner_colon
```

## Turning assumptions into data (the moat)

Literature gives population ranges that disagree by more than an order of
magnitude; reading more papers widens the randomisation, it does not make the
simulator more real. The bench programme that replaces the `assumption`
entries, in order of impact on the current task:

1. **Grasp pull-out rig** (load cell + linear stage + the actual gripper, ex vivo
   porcine colon and liver): tear force per bite and jaw friction coefficient →
   `tissue.tear_force_n`, `tissue.jaw_friction_coefficient`.
2. **Uniaxial strips and indentation on the same specimens**: Ogden / Prony
   fits with `fit_ogden` → `colon.*`, `liver.ogden_alpha`, `*.prony_*`; resolves
   the liver inconsistency above.
3. **Instrumented grasping with histology** (replicate Barrie 2018 on liver and
   with your jaws) → organ-specific injury parameters.
4. **Sim-to-real calibration**: same retraction on the phantom and in
   simulation, fit the remaining parameters by matching keypoint trajectories
   and tension; report the residual gap per parameter.

## References

Parameters cite their sources in `surgisim/data/parameters.yaml`. Main ones:
Barrie et al., Surg Endosc 2018, doi:10.1007/s00464-018-6172-6 ·
Carter et al., Med Image Anal 2001, doi:10.1016/s1361-8415(01)00048-2 ·
Chatelin et al., Biorheology 2011, doi:10.3233/BIR-2011-0584 ·
Bernal et al., IEEE TUFFC 2016, doi:10.1109/TUFFC.2015.2503601 ·
DeWall et al., IEEE TBME 2012, doi:10.1109/TBME.2011.2178848 ·
Lister et al., Ann Biomed Eng 2011, doi:10.1007/s10439-010-0227-8 ·
Davies et al., Br J Radiol 1994, doi:10.1259/0007-1285-67-803-1096 ·
Li et al., Technol Cancer Res Treat 2023, doi:10.1177/15330338231164195 ·
Lu et al., J Appl Clin Med Phys 2020, doi:10.1002/acm2.12887 ·
Okamura et al., IEEE TBME 2004, doi:10.1109/TBME.2004.831542.
Clinical references with DOIs still to verify: Castéra 2005 (elastography
cut-offs), Harker & Slichter 1972 (bleeding time), Lujan 1999 (breathing model).

The SO-ARM100 model is vendored from MuJoCo Menagerie (Apache-2.0); see
`surgisim/assets/so_arm100/NOTICE`.
