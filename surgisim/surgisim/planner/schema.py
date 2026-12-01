"""Plan schema, planning brief and plan validation.

The planner (LLM or rule-based) only chooses *which* skill to run next and
its parameters.  It never emits joint or Cartesian commands, and everything
it chooses is checked against a safety envelope derived from what is known
about the patient (diagnostics + population priors), never from simulator
ground truth.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..patient.sampler import DiagnosticProfile, Organ
from ..physiology.bleeding import bleeding_time_minutes
from ..tissue.damage import GraspInjuryAccumulator, GraspInjuryParams

SkillName = Literal[
    "approach", "grasp", "retract", "hold", "release", "retreat", "suction", "wait", "run_policy", "request_human", "abort"
]

SKILL_DOCS: dict[str, str] = {
    "approach": "Move the grasper above the free edge of the tissue. params: height_m (0.01-0.06).",
    "grasp": "Descend onto the free edge and close the jaws with force_n newtons (1-30). Fails if no tissue is in the jaws.",
    "retract": "Lift the grasped edge by lift_m (0.02-0.08) and fold it back by fold_m (0.03-0.08) to expose the target.",
    "hold": "Keep the retraction for duration_s seconds; grip is raised automatically toward the slip limit, never above max_grip_n.",
    "release": "Open the jaws.",
    "retreat": "Move the grasper up by height_m (0.01-0.08).",
    "suction": "Assistant suction of pooled blood for duration_s seconds at level (0-1).",
    "wait": "Do nothing for duration_s seconds (e.g. let haemostasis act, let tissue motion settle).",
    "run_policy": "Hand control to the learned retraction policy for duration_s seconds (only if available).",
    "request_human": "Stop and ask the supervising surgeon/engineer to take over. Use when risk exceeds the envelope.",
    "abort": "Release, retreat and end the task.",
}


class SkillParams(BaseModel):
    force_n: float | None = None
    height_m: float | None = None
    lift_m: float | None = None
    fold_m: float | None = None
    duration_s: float | None = None
    level: float | None = None
    max_grip_n: float | None = None


class PlanStep(BaseModel):
    skill: SkillName
    params: SkillParams = Field(default_factory=SkillParams)
    rationale: str = ""


class Plan(BaseModel):
    assessment: str
    risks: list[str]
    steps: list[PlanStep]


def plan_json_schema() -> dict[str, Any]:
    """JSON schema for structured outputs (every property required, nullable
    where optional, no additional properties)."""
    num = {"type": ["number", "null"]}
    params = {
        "type": "object",
        "properties": {k: num for k in SkillParams.model_fields},
        "required": list(SkillParams.model_fields),
        "additionalProperties": False,
    }
    step = {
        "type": "object",
        "properties": {
            "skill": {"type": "string", "enum": list(SKILL_DOCS)},
            "params": params,
            "rationale": {"type": "string"},
        },
        "required": ["skill", "params", "rationale"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "assessment": {"type": "string"},
            "risks": {"type": "array", "items": {"type": "string"}},
            "steps": {"type": "array", "items": step},
        },
        "required": ["assessment", "risks", "steps"],
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------- #
# Envelope and brief (what the planner is allowed to know)
# --------------------------------------------------------------------------- #

NOMINAL_INJURY = GraspInjuryParams(12.0, 165.0, 50.0)


class SafetyEnvelope(BaseModel):
    max_grip_n: float
    max_lift_m: float = 0.08
    max_fold_m: float = 0.08
    min_grip_n: float = 1.0
    max_duration_s: float
    tension_limit_n: float = 2.4

    @classmethod
    def for_task(cls, remaining_s: float, damage_estimate: float = 0.0, margin: float = 0.7) -> "SafetyEnvelope":
        acc = GraspInjuryAccumulator(NOMINAL_INJURY, damage=damage_estimate)
        cap = acc.max_safe_force(max(remaining_s, 0.05), margin=margin)
        return cls(max_grip_n=float(min(30.0, cap)), max_duration_s=float(max(remaining_s, 0.0)))


def planning_brief(profile: DiagnosticProfile, organ: Organ) -> dict[str, Any]:
    """Patient information as the planner may know it: the work-up and
    estimates computed from it with population medians (no hidden truth)."""
    brief: dict[str, Any] = {"organ": organ, "diagnostics": profile.model_dump(exclude_none=True)}
    stage = profile.fibrosis_stage_from_lsm()
    if stage:
        brief["fibrosis_stage_estimate"] = stage
    if profile.platelets_per_ul is not None:
        bt = bleeding_time_minutes(profile.platelets_per_ul)
        inr = profile.inr if profile.inr is not None else 1.0
        tau = 0.35 * bt * 60.0 * (1.0 + 1.0 * max(0.0, inr - 1.0))
        if profile.anticoagulated and profile.inr is None:
            tau *= 2.0
        brief["haemostasis_estimate"] = {
            "bleeding_time_min": round(bt, 1),
            "flow_decay_time_constant_s": round(tau, 0),
            "basis": "Harker-Slichter bleeding time from platelets, INR multiplier (population medians)",
        }
    else:
        brief["haemostasis_estimate"] = "unknown (no platelet count)"
    brief["known_limits"] = {
        "grasp_injury": "colon in vivo data: injury at >=50 N any duration, >=20 N for 30 s; ~10 N tolerated for 60 s",
        "tear_force_prior_n": "median ~4 N per bite, wide uncertainty (not measured for this patient)",
        "jaw_friction_prior": "0.25-0.6; grip must exceed tension / (2*mu) to avoid slip",
    }
    return brief


def scene_state(env: Any, results: list[dict], remaining_s: float) -> dict[str, Any]:
    info = env._info()
    return {
        "time_remaining_s": round(remaining_s, 2),
        "target_exposure": round(info["exposure"], 3),
        "grasped": info["grasped"],
        "grasp_tension_n": round(info["tension_n"], 3),
        "grip_force_n": round(info["grip_force_n"], 2),
        "estimated_grasp_damage_fraction": round(env.shield.damage_estimate.damage, 3),
        "field_occlusion_by_blood": round(info["occlusion"], 3),
        "blood_loss_ml": round(info["blood_loss_ml"], 2),
        "slips_so_far": info["slips"],
        "last_slip": info.get("last_slip"),
        "jaw_friction_upper_bound_from_slips": info.get("friction_upper_bound"),
        "recent_events": info["events"][-6:],
        "shield_interventions": info["shield_interventions"],
        "recent_skill_results": results[-6:],
    }


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_plan(plan: Plan, env_: SafetyEnvelope, policy_available: bool) -> tuple[Plan, list[str]]:
    """Return a plan that satisfies the envelope and the list of violations
    that had to be corrected (empty if the plan was already valid)."""
    issues: list[str] = []
    fixed: list[PlanStep] = []
    clamp = lambda v, lo, hi: float(np.clip(v, lo, hi))  # noqa: E731
    for i, st in enumerate(plan.steps):
        p = st.params.model_copy()
        tag = f"step {i} ({st.skill})"
        if st.skill == "grasp":
            if p.force_n is None:
                issues.append(f"{tag}: force_n missing, set to {min(6.0, env_.max_grip_n):.1f}")
                p.force_n = min(6.0, env_.max_grip_n)
            if not env_.min_grip_n <= p.force_n <= env_.max_grip_n:
                issues.append(f"{tag}: force_n {p.force_n} outside [{env_.min_grip_n}, {env_.max_grip_n:.1f}]")
                p.force_n = clamp(p.force_n, env_.min_grip_n, env_.max_grip_n)
        if st.skill == "hold":
            if p.max_grip_n is None or p.max_grip_n > env_.max_grip_n:
                if p.max_grip_n is not None:
                    issues.append(f"{tag}: max_grip_n {p.max_grip_n} above envelope {env_.max_grip_n:.1f}")
                p.max_grip_n = env_.max_grip_n
        if st.skill == "retract":
            for k, hi in (("lift_m", env_.max_lift_m), ("fold_m", env_.max_fold_m)):
                v = getattr(p, k)
                if v is not None and not 0.0 < v <= hi:
                    issues.append(f"{tag}: {k} {v} outside (0, {hi}]")
                    setattr(p, k, clamp(v, 0.01, hi))
        if st.skill in ("approach", "retreat") and p.height_m is not None and not 0.0 < p.height_m <= 0.08:
            issues.append(f"{tag}: height_m {p.height_m} outside (0, 0.08]")
            p.height_m = clamp(p.height_m, 0.01, 0.08)
        if st.skill in ("hold", "suction", "wait", "run_policy"):
            if p.duration_s is None or p.duration_s <= 0:
                issues.append(f"{tag}: duration_s missing or non-positive")
                p.duration_s = 1.0
            if p.duration_s > env_.max_duration_s:
                p.duration_s = env_.max_duration_s
        if st.skill == "suction":
            p.level = clamp(p.level if p.level is not None else 1.0, 0.0, 1.0)
        if st.skill == "run_policy" and not policy_available:
            issues.append(f"{tag}: no learned policy loaded; replaced with hold")
            fixed.append(PlanStep(skill="hold", params=SkillParams(duration_s=p.duration_s, max_grip_n=env_.max_grip_n), rationale=st.rationale))
            continue
        fixed.append(PlanStep(skill=st.skill, params=p, rationale=st.rationale))
    if not fixed:
        issues.append("empty plan; replaced with request_human")
        fixed = [PlanStep(skill="request_human", rationale="planner returned no steps")]
    return Plan(assessment=plan.assessment, risks=plan.risks, steps=fixed), issues
