"""M3 with the real M1 environment and the real M2 reasoning (no edits to them)."""

from datetime import datetime

from agent.controller import AgentController
from environment.io import load_environment, load_events
from mocks.mock_planning import MockPlanner
from mocks.mock_search import MockAllocator
from prediction import RiskPredictor
from reasoning.service import ReasoningService
from shared.errors import ErrorCode
from shared.results import ResultStatus
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType


def _conclusions(env, predictor) -> set[str]:
    predictions = [p for pt in env.list_patients("waiting") for p in predictor.predict_all(pt)]
    result = ReasoningService().rebuild(env.get_snapshot(), predictions)
    assert result.status == ResultStatus.OK, result.errors
    return {f"{c.predicate}({','.join(c.arguments)})" for c in result.data.conclusions}


def test_dl_prediction_leads_to_icu_through_m2_rules() -> None:
    conclusions = _conclusions(load_environment(), RiskPredictor())
    assert {"CriticalRisk(P1)", "RequiresICU(P1)", "RequiresUrgentEvaluation(P1)"} <= conclusions
    assert "RequiresICU(P2)" not in conclusions and "RequiresICU(P3)" not in conclusions
    assert {"RequiresEmergencyBed(P2)", "RequiresEmergencyBed(P3)"} <= conclusions


def test_new_critical_patient_gets_icu_requirement() -> None:
    env, predictor = load_environment(), RiskPredictor()
    env.apply_event(load_events()[0])  # P4 arrives with a single reading
    assert "RequiresICU(P4)" in _conclusions(env, predictor)


def test_full_agent_cycle_with_real_m1_m2_m3() -> None:
    agent = AgentController(
        environment=load_environment(),
        reasoning=ReasoningService(),
        prediction=RiskPredictor(),
        allocator=MockAllocator(),
        planner=MockPlanner(),
    )
    initial = agent.run_cycle()
    assert initial.plan is not None
    assert {p.source.value for p in initial.predictions} == {"ml", "dl"}
    assert any(c.predicate == "RequiresICU" for c in initial.inference.conclusions)

    adapted = agent.process_event(
        EnvironmentEvent(
            event_id="E1", type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
            timestamp=datetime(2026, 1, 1, 9, 20), entity_id="ICU1",
        )
    )
    assert adapted.replanned is True
    assert adapted.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
