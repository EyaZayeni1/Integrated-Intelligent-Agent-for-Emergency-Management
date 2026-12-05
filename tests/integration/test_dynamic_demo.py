from datetime import datetime

from app.composition import create_demo_agent
from app.cli import run_dynamic_scenarios
from environment.io import load_environment
from environment.state import Environment
from search import AllocationService
from shared.errors import ErrorCode
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import PhysiologicalMeasurement


def test_initial_decision_cycle() -> None:
    agent = create_demo_agent()
    response = agent.run_cycle()

    assert response.inference is not None
    assert response.allocation is not None
    assert response.plan is not None
    assignments = {
        (assignment.patient_id, assignment.requirement)
        for assignment in response.allocation.allocation.assignments
    }
    assert {
        ("P1", "RequiresSpecialist(P1,cardiology)"),
        ("P1", "RequiresICU(P1)"),
        ("P2", "RequiresEmergencyBed(P2)"),
        ("P3", "RequiresEmergencyBed(P3)"),
    } <= assignments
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
    assert adapted.allocation is not None
    assert adapted.allocation.allocation is not None
    assert adapted.allocation.trace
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
    assert [
        action.action_id for action in agent.execution.pending_plan.actions
    ] == ["A2", "A3", "A4", "A5", "A6"]

    next_action = agent.execute_next_action()
    assert next_action.action_id == "A2"
    assert next_action.status.value == "running"
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_resource_ids == ["ICU1"]

    while agent.execution.pending_plan is not None:
        agent.execute_next_action()
    patients = {
        patient.id: patient
        for patient in agent.environment.get_snapshot().patients
    }
    assert patients["P2"].assigned_resource_ids == ["EB1"]
    assert patients["P3"].assigned_resource_ids == ["EB2"]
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
    while agent.execution.pending_plan is not None:
        agent.execute_next_action()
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
    assert deteriorated.execution is None
    assert deteriorated.plan is None
    assert deteriorated.errors
    assert deteriorated.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
    assert deteriorated.allocation is not None
    assert any(
        line.startswith("Blocked: RequiresICU(P1)")
        for line in deteriorated.allocation.trace
    )
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_resource_ids == ["EB1"]


def test_blocked_icu_reallocation_preserves_trace_without_execution() -> None:
    agent = create_demo_agent(
        load_environment(),
        allocator=AllocationService(scope="all"),
    )
    agent.run_cycle()
    while agent.execution.pending_plan is not None:
        agent.execute_next_action()

    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-P2-WORSENS",
            type=EnvironmentEventType.PATIENT_UPDATED,
            timestamp=datetime(2026, 1, 1, 9, 15),
            entity_id="P2",
            payload={
                "measurement": {
                    "timestamp": datetime(2026, 1, 1, 9, 15),
                    "heart_rate": 138,
                    "systolic_blood_pressure": 80,
                    "oxygen_saturation": 85.0,
                    "temperature_celsius": 39.3,
                    "respiratory_rate": 30,
                }
            },
        )
    )

    assert response.allocation is not None
    assert any(
        line.startswith("Blocked: RequiresICU(P2)")
        for line in response.allocation.trace
    )
    assert response.plan is None
    assert response.execution is None
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P2"
    )
    assert patient.assigned_resource_ids == ["EB1"]


def test_demo_records_dynamic_scenario_traces(tmp_path) -> None:
    trace_path = tmp_path / "logs" / "dynamic_scenarios.log"

    trace = run_dynamic_scenarios(trace_path)

    assert trace_path.read_text(encoding="utf-8") == trace
    assert "ICU bed lost - replanning" in trace
    assert "Unmet: RequiresICU(P1) (critical)." in trace
    assert "Patient deterioration - replanning" in trace
    assert "Blocked: RequiresICU(P1)" in trace
    assert "NO_FEASIBLE_ALLOCATION" in trace
    assert "Resolution query: RequiresICU(P1)" in trace
    assert "Proved: True" in trace
    assert "Final P1 assignments" in trace
