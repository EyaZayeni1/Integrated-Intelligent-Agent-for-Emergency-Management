from datetime import datetime
from unittest.mock import Mock

from app.composition import create_demo_agent
from app.cli import run_dynamic_scenarios
from environment.io import load_environment
from environment.state import Environment
from search import AllocationService
from shared.errors import ErrorCode
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import PhysiologicalMeasurement
from shared.schemas.resource import HospitalResource, ResourceType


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
    assert adapted.plan is not None
    assert adapted.errors
    assert adapted.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
    assert not any(
        action.resource_id == "ICU1" for action in adapted.plan.actions
    )


def test_critical_arrival_after_icu_reservation_replans_without_preemption() -> None:
    agent = create_demo_agent()
    agent.prediction = Mock(wraps=agent.prediction)
    agent.reasoning = Mock(wraps=agent.reasoning)
    agent.allocator = Mock(wraps=agent.allocator)
    initial = agent.run_cycle()
    assert initial.plan is not None
    assert agent.execute_next_action().action_id == "A2"
    initial_prediction_calls = agent.prediction.predict_all.call_count
    initial_reasoning_calls = agent.reasoning.rebuild.call_count
    initial_allocation_calls = agent.allocator.allocate.call_count

    p1 = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert p1.assigned_resource_ids == ["ICU1"]
    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-P4-ARRIVAL",
            type=EnvironmentEventType.PATIENT_ADDED,
            timestamp=datetime(2026, 1, 1, 9, 20),
            entity_id="P4",
            payload={
                "age": 34,
                "symptoms": ["chest_pain", "shortness_of_breath"],
                "status": "waiting",
                "physiological_history": [
                    {
                        "timestamp": datetime(2026, 1, 1, 9, 20),
                        "heart_rate": 145,
                        "systolic_blood_pressure": 75,
                        "oxygen_saturation": 82.0,
                        "temperature_celsius": 39.2,
                        "respiratory_rate": 31,
                    }
                ],
            },
        )
    )

    assert response.replanned is True
    assert response.plan is not None
    assert response.errors
    assert response.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
    assert agent.prediction.predict_all.call_count == initial_prediction_calls + 1
    assert agent.reasoning.rebuild.call_count == initial_reasoning_calls + 1
    assert agent.allocator.allocate.call_count == initial_allocation_calls + 1
    assert any(
        prediction.patient_id == "P4"
        and prediction.risk_level.value == "critical"
        for prediction in response.predictions
    )
    patients = {
        patient.id: patient for patient in agent.environment.get_snapshot().patients
    }
    assert patients["P1"].assigned_resource_ids == ["ICU1"]
    assert patients["P4"].assigned_resource_ids == []
    assert agent.execution.pending_plan is not None
    assert not any(
        action.action_type in {"TransferToICU", "Transfer"}
        and action.patient_id == "P1"
        for action in response.plan.actions
    )


def test_critical_arrival_before_icu_reservation_executes_best_partial_allocation() -> None:
    agent = create_demo_agent()
    initial = agent.run_cycle()
    assert initial.plan is not None
    assert initial.execution is not None
    assert initial.execution.action_id == "A1"
    assert agent.environment.get_snapshot().resources[0].available

    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-P4-ARRIVAL-BEFORE-ICU",
            type=EnvironmentEventType.PATIENT_ADDED,
            timestamp=datetime(2026, 1, 1, 9, 20),
            entity_id="P4",
            payload={
                "age": 34,
                "symptoms": ["chest_pain", "shortness_of_breath"],
                "status": "waiting",
                "physiological_history": [
                    {
                        "timestamp": datetime(2026, 1, 1, 9, 20),
                        "heart_rate": 145,
                        "systolic_blood_pressure": 75,
                        "oxygen_saturation": 82.0,
                        "temperature_celsius": 39.2,
                        "respiratory_rate": 31,
                    }
                ],
            },
        )
    )

    assert response.replanned is True
    assert response.plan is not None
    assert response.execution is not None
    assert response.errors
    assert response.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
    assert any(
        assignment.patient_id == "P1"
        and assignment.resource_id == "ICU1"
        for assignment in response.allocation.allocation.assignments
    )
    patients = {
        patient.id: patient for patient in agent.environment.get_snapshot().patients
    }
    assert patients["P1"].assigned_resource_ids == ["ICU1"]
    assert patients["P4"].assigned_resource_ids == []
    assert agent.execution.pending_plan is not None
    assert any(
        action.action_type == "ReserveICUBed"
        and action.patient_id == "P1"
        for action in response.plan.actions
    )


def test_critical_arrival_replans_preserving_assignments_and_validating_partial_plan() -> None:
    agent = create_demo_agent()
    initial = agent.run_cycle()
    assert initial.plan is not None
    while agent.execution.pending_plan is not None:
        agent.execute_next_action()

    before = agent.environment.get_snapshot()
    preserved_assignments = {
        patient.id: (
            list(patient.assigned_staff_ids),
            list(patient.assigned_resource_ids),
        )
        for patient in before.patients
        if patient.id in {"P1", "P2", "P3"}
    }
    assert {patient_id for patient_id, _ in preserved_assignments.items()} == {
        "P1",
        "P2",
        "P3",
    }

    agent.prediction = Mock(wraps=agent.prediction)
    agent.reasoning = Mock(wraps=agent.reasoning)
    agent.allocator = Mock(wraps=agent.allocator)
    agent.planner = Mock(wraps=agent.planner)
    prediction_calls = agent.prediction.predict_all.call_count
    reasoning_calls = agent.reasoning.rebuild.call_count
    allocation_calls = agent.allocator.allocate.call_count
    planning_calls = agent.planner.generate_plan.call_count
    validation_calls = agent.planner.validate_plan.call_count

    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-P4-ARRIVAL-AFTER-ASSIGNMENTS",
            type=EnvironmentEventType.PATIENT_ADDED,
            timestamp=datetime(2026, 1, 1, 9, 20),
            entity_id="P4",
            payload={
                "age": 34,
                "symptoms": ["chest_pain", "shortness_of_breath"],
                "status": "waiting",
                "physiological_history": [
                    {
                        "timestamp": datetime(2026, 1, 1, 9, 20),
                        "heart_rate": 145,
                        "systolic_blood_pressure": 75,
                        "oxygen_saturation": 82.0,
                        "temperature_celsius": 39.2,
                        "respiratory_rate": 31,
                    }
                ],
            },
        )
    )

    assert response.replanned is True
    assert agent.prediction.predict_all.call_count == prediction_calls + 1
    assert agent.reasoning.rebuild.call_count == reasoning_calls + 1
    assert agent.allocator.allocate.call_count == allocation_calls + 1
    assert agent.planner.generate_plan.call_count == planning_calls + 1
    assert agent.planner.validate_plan.call_count == validation_calls + 1
    assert response.inference is not None
    assert {
        (fact.predicate, tuple(fact.arguments))
        for fact in response.inference.conclusions
    } >= {("CriticalRisk", ("P4",)), ("RequiresICU", ("P4",))}
    assert any(
        prediction.patient_id == "P4"
        and prediction.risk_level.value == "critical"
        for prediction in response.predictions
    )
    assert response.allocation is not None
    assert response.allocation.allocation is not None
    assert response.allocation.allocation.valid is True
    assert "Unmet: RequiresICU(P4) (critical)." in response.allocation.trace
    assert response.errors
    assert response.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
    assert response.plan is not None
    assert response.plan.valid is True
    replanned_allocation = agent.planner.generate_plan.call_args.args[1]
    assert replanned_allocation.assignments == response.allocation.allocation.assignments
    assert not any(
        assignment.patient_id == "P4"
        and assignment.resource_id == "ICU1"
        for assignment in replanned_allocation.assignments
    )
    validation_call = agent.planner.validate_plan.call_args_list[-1]
    assert validation_call.args[1].plan_id == response.plan.plan_id
    for action in response.plan.actions:
        assert not (action.patient_id == "P4" and action.resource_id == "ICU1")
        assert not (
            action.patient_id == "P1"
            and action.action_type in {"TransferToICU", "Transfer"}
        )

    after = agent.environment.get_snapshot()
    current_assignments = {
        patient.id: (
            list(patient.assigned_staff_ids),
            list(patient.assigned_resource_ids),
        )
        for patient in after.patients
        if patient.id in {"P1", "P2", "P3"}
    }
    assert current_assignments == preserved_assignments
    patient4 = next(patient for patient in after.patients if patient.id == "P4")
    assert "ICU1" not in patient4.assigned_resource_ids


def test_degraded_allocation_keeps_valid_empty_m5_plan() -> None:
    state = load_environment().get_snapshot()
    state.patients = []
    state.staff = []
    state.resources = []
    agent = create_demo_agent(Environment(state))
    agent.planner = Mock(wraps=agent.planner)
    agent.run_cycle()
    planning_calls = agent.planner.generate_plan.call_count
    validation_calls = agent.planner.validate_plan.call_count

    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-ONLY-CRITICAL-PATIENT",
            type=EnvironmentEventType.PATIENT_ADDED,
            timestamp=datetime(2026, 1, 1, 9, 20),
            entity_id="P1",
            payload={
                "age": 34,
                "symptoms": ["chest_pain", "shortness_of_breath"],
                "status": "waiting",
                "physiological_history": [
                    {
                        "timestamp": datetime(2026, 1, 1, 9, 20),
                        "heart_rate": 145,
                        "systolic_blood_pressure": 75,
                        "oxygen_saturation": 82.0,
                        "temperature_celsius": 39.2,
                        "respiratory_rate": 31,
                    }
                ],
            },
        )
    )

    assert response.replanned is True
    assert agent.planner.generate_plan.call_count == planning_calls + 1
    assert agent.planner.validate_plan.call_count == validation_calls + 1
    assert response.allocation is not None
    assert response.allocation.allocation is not None
    assert response.allocation.allocation.valid is True
    assert response.plan is not None
    assert response.plan.valid is True
    assert response.plan.actions == []
    assert response.errors
    assert response.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION


def test_irrelevant_resource_event_preserves_valid_pending_plan_and_reuses_predictions() -> None:
    snapshot = load_environment().get_snapshot()
    snapshot.resources.append(
        HospitalResource(id="EX1", type=ResourceType.EXAMINATION_ROOM)
    )
    agent = create_demo_agent(Environment(snapshot), allocator=AllocationService(scope="all"))
    agent.prediction = Mock(wraps=agent.prediction)
    agent.reasoning = Mock(wraps=agent.reasoning)
    agent.allocator = Mock(wraps=agent.allocator)
    agent.planner = Mock(wraps=agent.planner)
    initial = agent.run_cycle()
    assert initial.plan is not None
    original_pending = agent.execution.pending_plan
    assert original_pending is not None
    initial_prediction_calls = agent.prediction.predict_all.call_count
    initial_reasoning_calls = agent.reasoning.rebuild.call_count
    initial_allocation_calls = agent.allocator.allocate.call_count
    initial_plan_calls = agent.planner.generate_plan.call_count

    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-UNUSED-ROOM",
            type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
            timestamp=datetime(2026, 1, 1, 9, 20),
            entity_id="EX1",
        )
    )

    assert response.replanned is False
    assert response.message == "Event applied; the current plan remains valid."
    assert response.plan is not None
    assert [action.action_id for action in response.plan.actions] == [
        action.action_id for action in original_pending.actions
    ]
    assert agent.prediction.predict_all.call_count == initial_prediction_calls
    assert agent.reasoning.rebuild.call_count == initial_reasoning_calls
    assert agent.allocator.allocate.call_count == initial_allocation_calls
    assert agent.planner.generate_plan.call_count == initial_plan_calls


def test_emergency_bed_loss_replans_to_an_alternative_and_executes() -> None:
    agent = create_demo_agent()
    initial = agent.run_cycle()
    assert initial.plan is not None
    assert agent.execution.pending_plan is not None

    response = agent.process_event(
        EnvironmentEvent(
            event_id="EVT-EB1-UNAVAILABLE",
            type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
            timestamp=datetime(2026, 1, 1, 9, 10),
            entity_id="EB1",
            payload={"reason": "simulated_unavailable"},
        )
    )

    assert response.replanned is True
    assert response.errors == []
    assert response.plan is not None
    assert response.execution is not None
    assert any(
        action.patient_id == "P2"
        and action.action_type == "AssignEmergencyBed"
        and action.resource_id == "EB2"
        for action in response.plan.actions
    )
    assert any(
        line == "Unmet: RequiresEmergencyBed(P3) (normal)."
        for line in response.allocation.trace
    )
    while agent.execution.pending_plan is not None:
        agent.execute_next_action()

    patients = {
        patient.id: patient
        for patient in agent.environment.get_snapshot().patients
    }
    assert patients["P2"].assigned_resource_ids == ["EB2"]
    assert patients["P3"].assigned_resource_ids == []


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
    agent.prediction = Mock(wraps=agent.prediction)
    agent.reasoning = Mock(wraps=agent.reasoning)
    agent.allocator = Mock(wraps=agent.allocator)
    agent.planner = Mock(wraps=agent.planner)

    initial = agent.run_cycle()
    assert initial.execution is not None
    while agent.execution.pending_plan is not None:
        agent.execute_next_action()
    initial_patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert initial_patient.assigned_staff_ids == ["D2"]
    assert initial_patient.assigned_resource_ids == ["EB1"]
    prediction_calls = agent.prediction.predict_all.call_count
    reasoning_calls = agent.reasoning.rebuild.call_count
    allocation_calls = agent.allocator.allocate.call_count
    planning_calls = agent.planner.generate_plan.call_count
    validation_calls = agent.planner.validate_plan.call_count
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
    assert agent.prediction.predict_all.call_count == prediction_calls + 1
    assert agent.reasoning.rebuild.call_count == reasoning_calls + 1
    assert agent.allocator.allocate.call_count == allocation_calls + 1
    assert agent.planner.generate_plan.call_count == planning_calls + 1
    assert agent.planner.validate_plan.call_count == validation_calls + 1
    assert deteriorated.allocation is not None
    assert deteriorated.allocation.allocation is not None
    assert deteriorated.allocation.allocation.valid is True
    assert any(
        assignment.patient_id == "P1"
        and assignment.resource_id == "ICU1"
        for assignment in deteriorated.allocation.allocation.assignments
    )
    assert deteriorated.plan is not None and deteriorated.plan.valid
    transfer = next(
        action
        for action in deteriorated.plan.actions
        if action.action_type == "TransferToICU"
    )
    assert "PatientUnderTreatment(P1)" in transfer.preconditions
    assert "AssignedResource(P1,EB1)" in transfer.preconditions
    assert "Available(ICU1)" in transfer.preconditions
    planner_allocation = agent.planner.generate_plan.call_args.args[1]
    assert any(
        assignment.patient_id == "P1"
        and assignment.resource_id == "ICU1"
        for assignment in planner_allocation.assignments
    )
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_resource_ids == ["EB1"]
    assert patient.assigned_staff_ids == ["D2", "D1"]
    while agent.execution.pending_plan is not None:
        agent.execute_next_action()
    patient = next(
        patient
        for patient in agent.environment.get_snapshot().patients
        if patient.id == "P1"
    )
    assert patient.assigned_resource_ids == ["ICU1"]
    assert patient.assigned_staff_ids == ["D2", "D1"]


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
        line.startswith("Unmet: RequiresICU(P2)")
        for line in response.allocation.trace
    )
    assert response.plan is not None
    assert response.plan.valid is True
    assert response.plan.actions == []
    assert response.execution is None
    assert agent.execution.pending_plan is None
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
    assert "Emergency bed loss - successful replanning" in trace
    assert "Unmet: RequiresEmergencyBed(P3) (normal)." in trace
    assert "Final P2 assignments: staff=['D2'], resources=['EB2']" in trace
    assert "Patient deterioration - replanning" in trace
    assert "TransferToICU" in trace
    assert "NO_FEASIBLE_ALLOCATION" in trace
    assert "Resolution query: RequiresICU(P1)" in trace
    assert "Proved: True" in trace
    assert "Final P1 assignments: staff=['D2', 'D1'], resources=['ICU1']" in trace
