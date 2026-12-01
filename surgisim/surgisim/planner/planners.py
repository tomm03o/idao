"""Task planners: Claude (LLM) and a deterministic rule-based baseline.

Both implement ``plan(brief, state, envelope, trigger) -> Plan``.  The
rule-based planner is the reference the LLM planner must beat on the same
virtual patients; it also runs where no API access is available.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from .schema import SKILL_DOCS, Plan, PlanStep, SafetyEnvelope, SkillParams, plan_json_schema

log = logging.getLogger(__name__)


class Planner(Protocol):
    name: str

    def plan(self, brief: dict, state: dict, envelope: SafetyEnvelope, trigger: str) -> Plan: ...


# --------------------------------------------------------------------------- #
# Rule-based baseline
# --------------------------------------------------------------------------- #


@dataclass
class RuleBasedPlanner:
    name: str = "rules"
    base_grip_n: float = 6.0
    max_regrasps: int = 2
    _regrasps: int = 0

    def plan(self, brief: dict, state: dict, envelope: SafetyEnvelope, trigger: str) -> Plan:
        remaining = state["time_remaining_s"]
        grip = min(self.base_grip_n, envelope.max_grip_n)
        full = [
            PlanStep(skill="approach", params=SkillParams(height_m=0.03), rationale="position above free edge"),
            PlanStep(skill="grasp", params=SkillParams(force_n=grip), rationale="bite with moderate force"),
            PlanStep(skill="retract", params=SkillParams(lift_m=0.05, fold_m=0.07), rationale="fold flap back"),
            PlanStep(skill="hold", params=SkillParams(duration_s=remaining, max_grip_n=envelope.max_grip_n), rationale="keep exposure"),
        ]
        if trigger in ("tear", "injury"):
            return Plan(
                assessment=f"{trigger} detected; stop and hand over",
                risks=[trigger],
                steps=[
                    PlanStep(skill="release", rationale="unload tissue"),
                    PlanStep(skill="retreat", params=SkillParams(height_m=0.05), rationale="clear the field"),
                    PlanStep(skill="request_human", rationale=f"{trigger} requires surgeon assessment"),
                ],
            )
        if trigger == "tension_limit":
            return Plan(
                assessment="the retraction needs more tension than the safety envelope allows (tear force unknown)",
                risks=["tear"],
                steps=[PlanStep(skill="request_human",
                                rationale="hold the partial retraction; surgeon decides whether to accept more tension or change technique")],
            )
        if trigger == "occlusion":
            return Plan(
                assessment="field occluded by blood",
                risks=["bleeding"],
                steps=[
                    PlanStep(skill="suction", params=SkillParams(duration_s=min(4.0, remaining), level=1.0), rationale="clear field"),
                    PlanStep(skill="hold", params=SkillParams(duration_s=remaining, max_grip_n=envelope.max_grip_n), rationale="resume"),
                ],
            )
        if trigger in ("slip", "grasp_failed", "skill_failed"):
            self._regrasps += 1
            if self._regrasps > self.max_regrasps:
                return Plan(assessment="repeated grasp failures", risks=["slip"], steps=[PlanStep(skill="request_human", rationale="cannot hold tissue")])
            grip = self.base_grip_n * (1.0 + 0.5 * self._regrasps)
            slip = state.get("last_slip")
            ub = state.get("jaw_friction_upper_bound_from_slips")
            if slip and ub:
                # online identification: grip that would have held the observed tension
                mu = min(0.25, 0.8 * ub)
                grip = max(grip, 1.5 * slip["tension_n"] / (2.0 * mu))
            grip = min(envelope.max_grip_n, grip)
            full[1] = PlanStep(skill="grasp", params=SkillParams(force_n=grip), rationale="regrasp with more force")
            if state.get("grasped"):
                full = full[2:]
            return Plan(assessment=f"recover from {trigger}", risks=["slip"], steps=full)
        if state.get("grasped"):
            return Plan(assessment="continue", risks=[], steps=full[2:])
        return Plan(assessment="initial plan", risks=[], steps=full)


# --------------------------------------------------------------------------- #
# Claude planner
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """You are the task-level planner of a research robot that performs a tissue-retraction \
sub-task on phantoms and ex vivo tissue (never on patients). A low-level controller and an independent \
safety supervisor execute your plan; you choose only which skill to run next and its parameters.

Goal: expose the target under the tissue flap (exposure near 1.0) and keep it exposed until time runs out, \
while avoiding: grasp injury (force too high for too long), slip (force too low for the tension), tissue \
tear (too much tension), and bleeding that occludes the camera.

Skills (exact names):
{skills}

Rules:
- Stay inside the safety envelope you are given; anything outside it is clamped and reported back to you.
- Prefer the lowest grip force that holds: slip occurs when tension exceeds 2 * friction * grip, friction is \
uncertain (0.25-0.6), injury risk grows with force above ~12 N and with time.
- After a slip, scene_state gives last_slip (tension and grip at the slip) and jaw_friction_upper_bound_from_slips: \
the true friction is at most that value, so a grip of about 1.5 * tension / (2 * 0.8 * bound) is needed to hold.
- After a tear or injury: release, retreat and request_human. Never continue manipulating injured tissue.
- trigger "tension_limit" means the move needs more tension than the envelope allows: do not try to force it; \
hold what you have (smaller fold) or request_human.
- If the field is occluded by blood, use suction before anything else; with impaired haemostasis \
(long flow-decay time constant) expect bleeding to persist.
- If the robot is already grasping and exposure is good, prefer hold over re-doing earlier steps.
- Plans are executed step by step; you will be called again on any event, so plan only until the next \
decision point but always cover the remaining time when things go well.
- Keep rationales short and specific to the numbers you were given."""


class PlannerError(RuntimeError):
    pass


@dataclass
class ClaudePlanner:
    """Claude-based planner using structured outputs.

    Uses the Anthropic SDK; credentials resolve from the environment
    (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an ``ant auth login``
    profile).  Server-side refusal fallback is enabled.
    """

    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    client: Any = None
    name: str = "claude"
    transcript: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.client is None:
            import anthropic

            self.client = anthropic.Anthropic()

    def _request(self, messages: list[dict]) -> Plan:
        import anthropic

        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM_PROMPT.format(skills="\n".join(f"- {k}: {v}" for k, v in SKILL_DOCS.items())),
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": plan_json_schema()}},
                messages=messages,
            )
        except anthropic.RateLimitError as e:
            raise PlannerError(f"rate limited: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise PlannerError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise PlannerError(f"connection error: {e}") from e

        if response.stop_reason == "refusal":
            cat = getattr(getattr(response, "stop_details", None), "category", None)
            raise PlannerError(f"planner request was refused (category={cat})")
        if response.stop_reason == "max_tokens":
            raise PlannerError("planner response truncated at max_tokens")
        text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
        if text is None:
            raise PlannerError("planner response contained no text block")
        try:
            return Plan.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValueError) as e:
            raise PlannerError(f"planner returned invalid plan JSON: {e}") from e

    def plan(self, brief: dict, state: dict, envelope: SafetyEnvelope, trigger: str) -> Plan:
        payload = {
            "trigger": trigger,
            "patient_brief": brief,
            "scene_state": state,
            "safety_envelope": envelope.model_dump(),
        }
        messages = [{"role": "user", "content": "Plan the next steps.\n" + json.dumps(payload, indent=1, default=str)}]
        plan = self._request(messages)
        self.transcript.append({"request": payload, "plan": plan.model_dump()})
        return plan

    def repair(self, brief: dict, state: dict, envelope: SafetyEnvelope, plan: Plan, issues: list[str]) -> Plan:
        """One repair round: show the planner its envelope violations."""
        payload = {"patient_brief": brief, "scene_state": state, "safety_envelope": envelope.model_dump()}
        messages = [
            {"role": "user", "content": "Plan the next steps.\n" + json.dumps(payload, indent=1, default=str)},
            {"role": "assistant", "content": json.dumps(plan.model_dump())},
            {"role": "user", "content": "These parts of your plan violate the envelope; return a corrected plan:\n- " + "\n- ".join(issues)},
        ]
        fixed = self._request(messages)
        self.transcript.append({"repair_issues": issues, "plan": fixed.model_dump()})
        return fixed
