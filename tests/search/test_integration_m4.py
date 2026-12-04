"""Member 4 with the real Member 1/2/3/5 modules and Member 6's agent."""

import pytest

import app.composition as composition
from environment.io import load_environment
from planning import PlanningService
from prediction import RiskPredictor
from reasoning.service import ReasoningService
from shared.results import ResultStatus
from tests.integration import test_dynamic_demo as m6

from search import AllocationService


def derive(snapshot):
    predictor = RiskPredictor()
    predictions = [p for patient in snapshot.patients
                   for p in predictor.predict_all(patient)]
    latest = snapshot.model_copy(deep=True)
    for patient in latest.patients:
        patient.physiological_history = patient.physiological_history[-1:]
    return ReasoningService().rebuild(latest, predictions).data


def test_full_pipeline_allocation_is_accepted_by_the_planner():
    snapshot = load_environment().get_snapshot()
    inference = derive(snapshot)
    result = AllocationService(scope="all").allocate(snapshot, inference)
    assert result.status is ResultStatus.OK
    pairs = {(a.patient_id, a.staff_id or a.resource_id)
             for a in result.data.allocation.assignments}
    assert {("P1", "D1"), ("P1", "ICU1")} <= pairs
    assert {p for p, x in pairs if x.startswith("EB")} == {"P2", "P3"}

    planner = PlanningService()
    plan = planner.generate_plan(snapshot, result.data.allocation, inference)
    assert plan.status is ResultStatus.OK
    validation = planner.validate_plan(snapshot, plan.data)
    assert validation.data.valid


@pytest.fixture
def agent_with_m4(monkeypatch):
    monkeypatch.setattr(composition, "MockAllocator", lambda: AllocationService())


@pytest.mark.parametrize("name", [
    "test_initial_decision_cycle",
    "test_icu_unavailable_triggers_replanning",
    "test_executed_actions_update_environment_and_continue_remaining_plan",
    "test_patient_deterioration_triggers_prediction_replanning_and_execution",
])
def test_m6_dynamic_demo_passes_unchanged_with_allocation_service(agent_with_m4, name):
    getattr(m6, name)()


def test_fixture_really_swaps_the_mock(agent_with_m4):
    assert isinstance(composition.create_demo_agent().allocator, AllocationService)
