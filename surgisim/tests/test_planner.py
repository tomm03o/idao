import json
from types import SimpleNamespace

import numpy as np
import pytest

from surgisim.envs.retraction import RetractionConfig, TissueRetractionEnv
from surgisim.patient.sampler import DiagnosticProfile
from surgisim.planner.orchestrator import run_planned_episode
from surgisim.planner.planners import ClaudePlanner, PlannerError, RuleBasedPlanner
from surgisim.planner.schema import (
    Plan,
    PlanStep,
    SafetyEnvelope,
    SkillParams,
    plan_json_schema,
    planning_brief,
    validate_plan,
)


def _walk(schema):
    yield schema
    for v in schema.get("properties", {}).values():
        yield from _walk(v)
    if "items" in schema:
        yield from _walk(schema["items"])


def test_schema_is_strict():
    for node in _walk(plan_json_schema()):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


def test_validate_plan_clamps_and_reports():
    env = SafetyEnvelope(max_grip_n=10.0, max_duration_s=5.0)
    plan = Plan(
        assessment="x",
        risks=[],
        steps=[
            PlanStep(skill="grasp", params=SkillParams(force_n=35.0)),
            PlanStep(skill="retract", params=SkillParams(lift_m=0.2, fold_m=0.05)),
            PlanStep(skill="hold", params=SkillParams(duration_s=50.0, max_grip_n=40.0)),
            PlanStep(skill="run_policy", params=SkillParams(duration_s=2.0)),
        ],
    )
    fixed, issues = validate_plan(plan, env, policy_available=False)
    assert fixed.steps[0].params.force_n == 10.0
    assert fixed.steps[1].params.lift_m == pytest.approx(0.08)
    assert fixed.steps[2].params.duration_s == 5.0 and fixed.steps[2].params.max_grip_n == 10.0
    assert fixed.steps[3].skill == "hold"
    assert len(issues) == 4


def test_envelope_tightens_with_damage_and_time():
    a = SafetyEnvelope.for_task(5.0)
    b = SafetyEnvelope.for_task(60.0)
    c = SafetyEnvelope.for_task(60.0, damage_estimate=0.5)
    assert a.max_grip_n > b.max_grip_n > c.max_grip_n >= 12.0 * 0.999


def test_brief_contains_no_simulator_truth():
    prof = DiagnosticProfile(liver_stiffness_kpa=13.0, platelets_per_ul=80_000, inr=1.4)
    b = planning_brief(prof, "liver")
    assert b["fibrosis_stage_estimate"] == "F4"
    text = json.dumps(b)
    for hidden in ("tear_force_n\"", "jaw_friction\"", "latent"):
        assert hidden not in text


class _FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def _resp(payload=None, stop_reason="end_turn"):
    content = [] if payload is None else [SimpleNamespace(type="text", text=json.dumps(payload))]
    return SimpleNamespace(stop_reason=stop_reason, content=content, stop_details=SimpleNamespace(category="other"))


def _fake_client(responses):
    msgs = _FakeMessages(responses)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


GOOD = {
    "assessment": "ok",
    "risks": ["slip"],
    "steps": [
        {"skill": "approach", "params": {k: None for k in SkillParams.model_fields} | {"height_m": 0.03}, "rationale": "a"},
        {"skill": "request_human", "params": {k: None for k in SkillParams.model_fields}, "rationale": "b"},
    ],
}


def test_claude_planner_request_shape_and_parse():
    client, msgs = _fake_client([_resp(GOOD)])
    pl = ClaudePlanner(client=client)
    plan = pl.plan({"organ": "colon"}, {"time_remaining_s": 10}, SafetyEnvelope.for_task(10.0), "start")
    assert [s.skill for s in plan.steps] == ["approach", "request_human"]
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["fallbacks"] == "default"
    assert "thinking" not in kw and "temperature" not in kw


def test_claude_planner_errors():
    client, _ = _fake_client([_resp(stop_reason="refusal")])
    with pytest.raises(PlannerError, match="refused"):
        ClaudePlanner(client=client).plan({}, {}, SafetyEnvelope.for_task(5.0), "start")
    client, _ = _fake_client([SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="{bad")])])
    with pytest.raises(PlannerError, match="invalid plan JSON"):
        ClaudePlanner(client=client).plan({}, {}, SafetyEnvelope.for_task(5.0), "start")


def test_orchestrator_with_rule_planner_succeeds():
    env = TissueRetractionEnv(RetractionConfig(organ="colon", episode_s=10.0))
    log, m = run_planned_episode(env, RuleBasedPlanner(), DiagnosticProfile(deep_neuromuscular_block=True), seed=21)
    assert [s["skill"] for s in log.plans[0]["steps"]] == ["approach", "grasp", "retract", "hold"]
    assert m["success"], m
    assert env.step_count == env.max_steps


def test_orchestrator_handles_planner_failure_by_handing_over():
    client, _ = _fake_client([_resp(stop_reason="refusal")])
    env = TissueRetractionEnv(RetractionConfig(organ="colon", episode_s=3.0))
    log, m = run_planned_episode(env, ClaudePlanner(client=client), DiagnosticProfile(), seed=1, simulate_latency=False)
    assert log.stop_reason == "request_human"
    assert log.plans[0]["risks"] == ["planner_failure"]
    assert not m["success"]
