"""Closed-loop execution of planner output with event-driven replanning.

Loop
  brief + scene state + envelope --> planner --> validated plan
  for each step: run the skill through the shield
      success      -> next step
      interrupted  -> replan with the event as trigger
      failed       -> replan with "skill_failed"/"grasp_failed"
  request_human / abort / time over -> stop

While the planner is thinking, time keeps passing for the patient: with
``simulate_latency`` the wall-clock latency of each planning call is played
back in the simulator as a hold, as it would be on a real robot.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from ..control.skills import SkillExecutor, SkillResult
from ..envs.retraction import TissueRetractionEnv
from ..patient.sampler import DiagnosticProfile
from .planners import Planner, PlannerError
from .schema import Plan, PlanStep, SafetyEnvelope, planning_brief, scene_state, validate_plan


@dataclass
class EpisodeLog:
    planner: str
    plans: list[dict] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)
    validation_issues: list[list[str]] = field(default_factory=list)
    planner_latency_s: list[float] = field(default_factory=list)
    stop_reason: str = ""


def _run_step(ex: SkillExecutor, st: PlanStep, policy: Callable | None) -> SkillResult:
    p = st.params
    if st.skill == "approach":
        return ex.approach(height_m=p.height_m or 0.03)
    if st.skill == "grasp":
        return ex.grasp(force_n=p.force_n or 6.0)
    if st.skill == "retract":
        return ex.retract(lift_m=p.lift_m or 0.05, fold_m=p.fold_m or 0.07)
    if st.skill == "hold":
        return ex.hold(duration_s=p.duration_s or 1.0, max_force_n=p.max_grip_n or 12.0)
    if st.skill == "release":
        return ex.release()
    if st.skill == "retreat":
        return ex.retreat(height_m=p.height_m or 0.05)
    if st.skill == "suction":
        return ex.suction(duration_s=p.duration_s or 3.0, level=p.level if p.level is not None else 1.0)
    if st.skill == "wait":
        return ex.wait(duration_s=p.duration_s or 1.0)
    if st.skill == "run_policy":
        assert policy is not None
        return ex.run_policy(policy, duration_s=p.duration_s or 1.0)
    raise ValueError(f"unexpected skill {st.skill}")


def run_planned_episode(
    env: TissueRetractionEnv,
    planner: Planner,
    profile: DiagnosticProfile,
    seed: int,
    policy: Callable[[np.ndarray], np.ndarray] | None = None,
    max_planning_calls: int = 8,
    simulate_latency: bool = True,
    max_latency_s: float = 5.0,
) -> tuple[EpisodeLog, dict]:
    env.reset(seed=seed, options={"profile": profile})
    ex = SkillExecutor(env)
    log = EpisodeLog(planner=planner.name)
    brief = planning_brief(profile, env.cfg.organ)
    trigger = "start"
    calls = 0

    def remaining() -> float:
        return (env.max_steps - env.step_count) * env.cfg.control_dt

    while not ex.done and calls < max_planning_calls:
        state = scene_state(env, log.results, remaining())
        envelope = SafetyEnvelope.for_task(remaining(), env.shield.damage_estimate.damage)
        t0 = time.monotonic()
        try:
            plan = planner.plan(brief, state, envelope, trigger)
            plan, issues = validate_plan(plan, envelope, policy is not None)
            if issues and hasattr(planner, "repair"):
                repaired = planner.repair(brief, state, envelope, plan, issues)  # type: ignore[attr-defined]
                plan, issues2 = validate_plan(repaired, envelope, policy is not None)
                issues = issues + [f"after repair: {i}" for i in issues2]
        except PlannerError as e:
            plan = Plan(assessment=f"planner unavailable: {e}", risks=["planner_failure"],
                        steps=[PlanStep(skill="request_human", rationale=str(e))])
            issues = []
        latency = time.monotonic() - t0
        calls += 1
        log.planner_latency_s.append(latency)
        log.plans.append({"trigger": trigger, **plan.model_dump()})
        log.validation_issues.append(issues)
        if simulate_latency and latency > env.cfg.control_dt and not ex.done:
            r = ex.wait(min(latency, max_latency_s))
            if r.status == "interrupted":
                log.results.append(asdict(r))
                trigger = r.reason
                continue

        trigger = ""
        for st in plan.steps:
            if st.skill in ("request_human", "abort"):
                if st.skill == "abort":
                    log.results.append(asdict(ex.release()))
                    log.results.append(asdict(ex.retreat()))
                log.stop_reason = st.skill
                break
            res = _run_step(ex, st, policy)
            log.results.append(asdict(res))
            if res.status == "interrupted":
                trigger = res.reason
                break
            if res.status == "failed":
                if res.reason == "tension_limit":
                    trigger = "tension_limit"
                else:
                    trigger = "grasp_failed" if res.name.startswith("grasp") else "skill_failed"
                break
        if log.stop_reason:
            break
        if not trigger:
            if ex.done or remaining() <= 0:
                break
            trigger = "plan_completed_with_time_remaining"

    if not log.stop_reason:
        log.stop_reason = "time_over" if remaining() <= 0 else ("episode_over" if ex.done else "planning_budget")
    # if the planner stopped early, keep the arm still until the episode ends (hand-over time)
    while env.step_count < env.max_steps and not env.tear.torn and not env.injury.injured:
        env.step(np.array([0.0, 0.0, 0.0, -1.0 if env.grasped_vid is None else -0.5 + 1.5 * max(env.grip_force, 1.0) / 40.0]))
    from ..eval import episode_metrics

    return log, episode_metrics(env)


def log_to_dict(log: EpisodeLog) -> dict[str, Any]:
    return asdict(log)
