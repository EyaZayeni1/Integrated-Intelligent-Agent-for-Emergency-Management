from datetime import datetime

from app.composition import create_demo_agent
from app.cli import run_dynamic_scenarios
from environment.io import load_environment
from environment.state import Environment
from shared.errors import ErrorCode
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import PhysiologicalMeasurement


def test_initial_decision_cycle() -> None:
    agent = create_demo_agent()
    response = agent.run_cycle()

    assert response.inference is not None
    assert response.allocation is not None
    assert response.plan is not None
    assert any(
        conclusion.predicate == "RequiresICU"
        for conclusion in response.inference.conclusions
    )


def test_icu_unavailable_triggers_replanning() -> None:
    agent = create_demo_agent()
    initial = agent.run_cycle()
    assert initial.plan is not None

    event = EnvironmentEvent(
        event_id="E1",
        type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
        timestamp=datetime.now(),
        entity_id="ICU1",
    )
    adapted = agent.process_event(event)

    assert adapted.replanned is True
    assert adapted.plan is None
    assert adapted.errors
    assert adapted.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION


def test_executed_actions_update_environment_and_continue_remaining_plan() -> None:
    agent = create_demo_agent()
    initial = agent.run_cycle()

    assert initial.execution is not None
    assert initial.execution.action_id == "A1"
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_staff_ids == ["D1"]
    assert agent.execution.pending_plan is not None
    assert [action.action_id for action in agent.execution.pending_plan.actions] == ["A2"]

    next_action = agent.execute_next_action()
    assert next_action.action_id == "A2"
    assert next_action.status.value == "completed"
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_resource_ids == ["ICU1"]
    assert agent.execution.pending_plan is None


def test_patient_deterioration_triggers_prediction_replanning_and_execution() -> None:
    snapshot = load_environment().get_snapshot()
    patient = next(patient for patient in snapshot.patients if patient.id == "P1")
    patient.physiological_history = [
        PhysiologicalMeasurement(
            timestamp=datetime(2026, 1, 1, 9, 0),
            heart_rate=80,
            systolic_blood_pressure=120,
            oxygen_saturation=99.0,
            temperature_celsius=37.0,
        )
    ]
    agent = create_demo_agent(Environment(snapshot))

    initial = agent.run_cycle()
    assert initial.execution is not None
    assert initial.execution.status.value == "completed"
    assert not any(
        fact.predicate == "RequiresICU" and fact.arguments == ["P1"]
        for fact in initial.inference.conclusions
    )

    deteriorated = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-P1-WORSENS",
            type=EnvironmentEventType.PATIENT_UPDATED,
            timestamp=datetime(2026, 1, 1, 9, 30),
            entity_id="P1",
            payload={
                "measurement": {
                    "timestamp": datetime(2026, 1, 1, 9, 30),
                    "heart_rate": 138,
                    "systolic_blood_pressure": 80,
                    "oxygen_saturation": 85.0,
                    "temperature_celsius": 39.3,
                }
            },
        )
    )

    assert deteriorated.replanned is True
    assert any(
        prediction.patient_id == "P1"
        and prediction.risk_level.value == "critical"
        for prediction in deteriorated.predictions
    )
    assert any(
        fact.predicate == "RequiresICU" and fact.arguments == ["P1"]
        for fact in deteriorated.inference.conclusions
    )
    assert deteriorated.execution is not None
    assert deteriorated.execution.action_id == "A1"

    icu_action = agent.execute_next_action()
    assert icu_action.action_id == "A2"
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_resource_ids == ["ICU1"]


def test_demo_records_dynamic_scenario_traces(tmp_path) -> None:
    trace_path = tmp_path / "logs" / "dynamic_scenarios.log"

    trace = run_dynamic_scenarios(trace_path)

    assert trace_path.read_text(encoding="utf-8") == trace
    assert "ICU bed lost - replanning" in trace
    assert "Patient deterioration - replanning" in trace
    assert "Resolution query: RequiresICU(P1)" in trace
    assert "Proved: True" in trace
    assert "Final P1 assignments" in trace
