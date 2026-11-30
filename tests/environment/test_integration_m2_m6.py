"""The environment as seen by the other modules (no edits to their code).

- M2: feed our scenario into M2's own environment_facts() / ReasoningService.
- M6: use Environment as a drop-in replacement for MockEnvironment.
"""

from datetime import datetime

from agent.controller import AgentController
from environment.io import load_environment
from mocks.mock_planning import MockPlanner
from mocks.mock_prediction import MockRiskPredictor
from mocks.mock_search import MockAllocator
from reasoning.conversion import environment_facts
from reasoning.service import ReasoningService
from shared.errors import ErrorCode
from shared.results import ResultStatus
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType

from .helpers import reading


def _facts(snapshot) -> set[str]:
    return {f"{f.predicate}({','.join(f.arguments)})" for f in environment_facts(snapshot)}


def test_m2_expected_facts_from_scenario(env) -> None:
    facts = _facts(env.snapshot_latest_vitals())
    expected = {
        "Patient(P1)", "Age(P1,72)", "HasSymptom(P1,chest_pain)",
        "HasSymptom(P1,shortness_of_breath)", "PatientWaiting(P1)",
        "Patient(P2)", "Age(P2,45)", "HasSymptom(P2,fever)", "PatientWaiting(P2)",
        "Patient(P3)", "Age(P3,30)", "HasSymptom(P3,abdominal_pain)", "PatientWaiting(P3)",
        "Doctor(D1)", "Specialty(D1,cardiology)", "Doctor(D2)", "Specialty(D2,general)",
        "Bed(ICU1)", "Type(ICU1,icu_bed)", "Bed(EB1)", "Type(EB1,emergency_bed)",
        "Bed(EB2)", "Type(EB2,emergency_bed)",
        "Available(D1)", "Available(D2)", "Available(ICU1)", "Available(EB1)", "Available(EB2)",
        "LowBloodPressure(P1)", "OxygenSaturation(P1,87.0)", "Temperature(P1,39.0)",
    }
    assert expected <= facts
    assert "LowBloodPressure(P2)" not in facts


def test_unavailable_resource_loses_available_fact(env) -> None:
    env.set_resource_available("ICU1", False)
    assert "Available(ICU1)" not in _facts(env.get_snapshot())


def test_trimmed_snapshot_gives_one_vital_fact_per_patient(env) -> None:
    full = [f for f in environment_facts(env.get_snapshot()) if f.predicate == "OxygenSaturation"]
    trimmed = [f for f in environment_facts(env.snapshot_latest_vitals()) if f.predicate == "OxygenSaturation"]
    assert len(full) == 15 and len(trimmed) == 3


def test_recovery_is_seen_only_with_latest_vitals(env) -> None:
    """Why snapshot_latest_vitals exists: an old low-BP reading stays in history."""
    env.record_vitals("P1", reading(30, bp=125, spo2=98.0, temp=37.0))
    assert "LowBloodPressure(P1)" in _facts(env.get_snapshot())  # stale evidence
    assert "LowBloodPressure(P1)" not in _facts(env.snapshot_latest_vitals())


def test_m2_rebuild_on_scenario(env) -> None:
    snapshot = env.snapshot_latest_vitals()
    predictor = MockRiskPredictor()
    predictions = [p for patient in env.list_patients() for p in predictor.predict_all(patient)]
    result = ReasoningService().rebuild(snapshot, predictions)
    assert result.status == ResultStatus.OK, result.errors
    conclusions = {f"{f.predicate}({','.join(f.arguments)})" for f in result.data.conclusions}
    assert {"CriticalRisk(P1)", "RequiresICU(P1)", "RequiresSpecialist(P1,cardiology)"} <= conclusions
    assert {"RequiresEmergencyBed(P2)", "RequiresEmergencyBed(P3)"} <= conclusions


def _agent(env) -> AgentController:
    return AgentController(
        environment=env,
        reasoning=ReasoningService(),
        prediction=MockRiskPredictor(),
        allocator=MockAllocator(),
        planner=MockPlanner(),
    )


def test_drop_in_replacement_for_mock_environment() -> None:
    """Same checks as tests/integration/test_dynamic_demo.py, with our class."""
    agent = _agent(load_environment())
    initial = agent.run_cycle()
    assert initial.plan is not None
    assert any(c.predicate == "RequiresICU" for c in initial.inference.conclusions)

    adapted = agent.process_event(
        EnvironmentEvent(
            event_id="E1", type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
            timestamp=datetime(2026, 1, 1, 9, 20), entity_id="ICU1",
        )
    )
    assert adapted.replanned is True
    assert adapted.plan is None
    assert adapted.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
