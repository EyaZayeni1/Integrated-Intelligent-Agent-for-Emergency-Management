from datetime import datetime

from agent.controller import AgentController
from mocks.mock_environment import MockEnvironment
from mocks.mock_prediction import MockRiskPredictor
from mocks.mock_search import MockAllocator
from planning import PlanningService
from reasoning.service import ReasoningService
from shared.errors import ErrorCode
from shared.results import ResultStatus
from shared.schemas.allocation import ResourceAllocation, ResourceAssignment, SearchStrategy
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.inference import Fact, LogicalInferenceResult
from shared.schemas.planning import ActionPlan, PlanningAction


def _allocation(*assignments: ResourceAssignment, revision: int = 1) -> ResourceAllocation:
    return ResourceAllocation(
        allocation_id="ALLOC-T",
        state_revision=revision,
        assignments=list(assignments),
        estimated_cost=float(len(assignments)),
        strategy_used=SearchStrategy.A_STAR,
    )


def _inference(*conclusions: Fact) -> LogicalInferenceResult:
    return LogicalInferenceResult(conclusions=list(conclusions), trace=[])


def _critical_inference() -> LogicalInferenceResult:
    return _inference(
        Fact(predicate="CriticalRisk", arguments=["P1"]),
        Fact(predicate="RequiresICU", arguments=["P1"]),
        Fact(predicate="RequiresSpecialist", arguments=["P1", "cardiology"]),
    )


def _standard_allocation() -> ResourceAllocation:
    return _allocation(
        ResourceAssignment(
            patient_id="P1", staff_id="D1", requirement="cardiologist"
        ),
        ResourceAssignment(patient_id="P1", resource_id="ICU1", requirement="icu"),
    )


def test_generate_plan_creates_ordered_actions_with_preconditions_and_effects() -> None:
    snapshot = MockEnvironment().get_snapshot()
    result = PlanningService().generate_plan(
        snapshot, _standard_allocation(), _critical_inference()
    )

    assert result.status == ResultStatus.OK
    assert result.data is not None
    plan = result.data
    assert plan.plan_id == "PLAN-ALLOC-T"
    assert plan.state_revision == snapshot.revision
    assert plan.allocation_id == "ALLOC-T"
    assert plan.estimated_steps == len(plan.actions) == 2
    assert [action.action_id for action in plan.actions] == ["A1", "A2"]

    doctor, bed = plan.actions
    assert doctor.action_type == "AssignDoctor"
    assert doctor.patient_id == "P1" and doctor.staff_id == "D1"
    assert doctor.preconditions == ["PatientWaiting(P1)", "Available(D1)"]
    assert "DoctorAssigned(P1,D1)" in doctor.effects
    assert "PatientUnderTreatment(P1)" in doctor.effects
    assert "NotAvailable(D1)" not in doctor.effects  # doctor capacity is 2

    assert bed.action_type == "ReserveICUBed"
    assert bed.patient_id == "P1" and bed.resource_id == "ICU1"
    assert bed.preconditions == ["RequiresICU(P1)", "Available(ICU1)"]
    assert "PatientAssignedToICU(P1)" in bed.effects
    assert "NotAvailable(ICU1)" in bed.effects


def test_valid_plan_passes_simulation() -> None:
    snapshot = MockEnvironment().get_snapshot()
    planner = PlanningService()
    plan = planner.generate_plan(
        snapshot, _standard_allocation(), _critical_inference()
    ).data
    assert plan is not None

    validation = planner.validate_plan(snapshot, plan)
    assert validation.status == ResultStatus.OK
    assert validation.data is not None
    assert validation.data.valid
    assert validation.data.failed_action_index is None
    assert all("applied" in line for line in validation.data.trace[1:])


def test_stale_plan_is_rejected() -> None:
    snapshot = MockEnvironment().get_snapshot()
    planner = PlanningService()
    plan = planner.generate_plan(
        snapshot, _standard_allocation(), _critical_inference()
    ).data
    assert plan is not None

    newer = snapshot.model_copy(deep=True)
    newer.revision += 1
    validation = planner.validate_plan(newer, plan)
    assert validation.status == ResultStatus.INVALID
    assert validation.data is not None
    assert not validation.data.valid
    assert validation.data.unsatisfied_preconditions == ["StaleStateRevision"]


def test_unavailable_icu_bed_blocks_the_reservation() -> None:
    environment = MockEnvironment()
    snapshot = environment.get_snapshot()
    planner = PlanningService()
    plan = planner.generate_plan(
        snapshot, _standard_allocation(), _critical_inference()
    ).data
    assert plan is not None

    unavailable = environment.get_snapshot()
    unavailable.resources[0].available = False
    validation = planner.validate_plan(unavailable, plan)
    assert validation.status == ResultStatus.INVALID
    assert validation.data is not None
    assert validation.data.failed_action_index == 1
    assert "Available(ICU1)" in validation.data.unsatisfied_preconditions


def test_icu_reservation_requires_m2_conclusion() -> None:
    snapshot = MockEnvironment().get_snapshot()
    planner = PlanningService()
    # CriticalRisk exists but the ICU requirement was not derived.
    plan = planner.generate_plan(
        snapshot,
        _standard_allocation(),
        _inference(Fact(predicate="CriticalRisk", arguments=["P1"])),
    ).data
    assert plan is not None
    assert plan.actions[1].preconditions == ["RequiresICU(P1)", "Available(ICU1)"]

    validation = planner.validate_plan(snapshot, plan)
    assert validation.status == ResultStatus.INVALID
    assert validation.data is not None
    assert "RequiresICU(P1)" in validation.data.unsatisfied_preconditions


def test_staff_and_resource_in_one_assignment_become_two_actions() -> None:
    snapshot = MockEnvironment().get_snapshot()
    plan = PlanningService().generate_plan(
        snapshot,
        _allocation(
            ResourceAssignment(
                patient_id="P1",
                staff_id="D1",
                resource_id="ICU1",
                requirement="icu",
            )
        ),
        _critical_inference(),
    ).data
    assert plan is not None
    assert [action.action_type for action in plan.actions] == [
        "AssignDoctor",
        "ReserveICUBed",
    ]
    assert plan.actions[1].preconditions[0] == "RequiresICU(P1)"


def test_existing_emergency_bed_patient_gets_valid_atomic_icu_transfer_plan() -> None:
    from environment.io import load_environment
    from shared.schemas.patient import PatientStatus

    snapshot = load_environment().get_snapshot()
    patient = next(patient for patient in snapshot.patients if patient.id == "P1")
    patient.status = PatientStatus.UNDER_TREATMENT
    patient.assigned_staff_ids = ["D2"]
    patient.assigned_resource_ids = ["EB1"]
    next(staff for staff in snapshot.staff if staff.id == "D2").assigned_patient_ids = [
        "P1"
    ]
    next(resource for resource in snapshot.resources if resource.id == "EB1").available = (
        False
    )
    planner = PlanningService()
    allocation = _allocation(
        ResourceAssignment(
            patient_id="P1", staff_id="D1", requirement="cardiologist"
        ),
        ResourceAssignment(patient_id="P1", resource_id="ICU1", requirement="icu"),
        revision=snapshot.revision,
    )
    result = planner.generate_plan(snapshot, allocation, _critical_inference())

    assert result.status == ResultStatus.OK
    assert result.data is not None
    doctor, transfer = result.data.actions
    assert doctor.action_type == "AssignDoctor"
    assert "PatientUnderTreatment(P1)" in doctor.preconditions
    assert transfer.action_type == "TransferToICU"
    assert transfer.resource_id == "ICU1"
    assert {
        "PatientUnderTreatment(P1)",
        "RequiresICU(P1)",
        "Available(ICU1)",
        "AssignedResource(P1,EB1)",
    } <= set(transfer.preconditions)
    assert {
        "PatientResourceReleased(P1,EB1)",
        "PatientAssignedToICU(P1)",
        "AssignedResource(P1,ICU1)",
        "Available(EB1)",
        "NotAvailable(ICU1)",
    } <= set(transfer.effects)
    validation = planner.validate_plan(snapshot, result.data)
    assert validation.status == ResultStatus.OK
    assert validation.data is not None and validation.data.valid

    unavailable = snapshot.model_copy(deep=True)
    next(resource for resource in unavailable.resources if resource.id == "ICU1").available = (
        False
    )
    rejected = planner.validate_plan(unavailable, result.data)
    assert rejected.status == ResultStatus.INVALID
    assert rejected.data is not None and not rejected.data.valid
    assert "Available(ICU1)" in rejected.data.unsatisfied_preconditions
    patient_after_rejection = next(
        patient for patient in unavailable.patients if patient.id == "P1"
    )
    assert patient_after_rejection.assigned_resource_ids == ["EB1"]


def test_empty_allocation_is_a_valid_empty_plan() -> None:
    snapshot = MockEnvironment().get_snapshot()
    planner = PlanningService()
    result = planner.generate_plan(snapshot, _allocation(), _critical_inference())
    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert result.data.actions == []
    assert planner.validate_plan(snapshot, result.data).data.valid


def test_bad_inputs_return_module_results_instead_of_raising() -> None:
    planner = PlanningService()
    snapshot = MockEnvironment().get_snapshot()

    for args in (
        (object(), _allocation(), _critical_inference()),
        (snapshot, object(), _critical_inference()),
        (snapshot, _allocation(), object()),
        (snapshot, _allocation(revision=99), _critical_inference()),
    ):
        result = planner.generate_plan(*args)  # type: ignore[arg-type]
        assert result.status == ResultStatus.INVALID
        assert result.errors

    validation = planner.validate_plan(snapshot, object())  # type: ignore[arg-type]
    assert validation.status == ResultStatus.INVALID
    assert validation.errors


def test_unknown_allocation_ids_are_rejected() -> None:
    snapshot = MockEnvironment().get_snapshot()
    result = PlanningService().generate_plan(
        snapshot,
        _allocation(
            ResourceAssignment(patient_id="P404", resource_id="ICU1", requirement="icu")
        ),
        _critical_inference(),
    )
    assert result.status == ResultStatus.INVALID
    assert result.errors[0].code == ErrorCode.INVALID_INPUT


def test_lifecycle_status_action_is_validated() -> None:
    snapshot = MockEnvironment().get_snapshot()
    planner = PlanningService()
    plan = ActionPlan(
        plan_id="PLAN-LIFECYCLE",
        state_revision=snapshot.revision,
        allocation_id="none",
        actions=[
            PlanningAction(
                action_id="A1",
                action_type="AssignDoctor",
                patient_id="P1",
                staff_id="D1",
                preconditions=["PatientWaiting(P1)", "Available(D1)"],
                effects=["DoctorAssigned(P1,D1)", "PatientUnderTreatment(P1)"],
            ),
            PlanningAction(
                action_id="A2",
                action_type="ChangePatientStatus",
                patient_id="P1",
                preconditions=["PatientUnderTreatment(P1)"],
                effects=["PatientStatus(P1,transferred)"],
            ),
        ],
        estimated_steps=2,
    )
    validation = planner.validate_plan(snapshot, plan)
    assert validation.status == ResultStatus.OK
    assert validation.data is not None and validation.data.valid


def test_agent_cycle_runs_with_real_planner() -> None:
    agent = AgentController(
        environment=MockEnvironment(),
        reasoning=ReasoningService(),
        prediction=MockRiskPredictor(),
        allocator=MockAllocator(),
        planner=PlanningService(),
    )
    response = agent.run_cycle()
    assert response.plan is not None
    assert [action.action_type for action in response.plan.actions] == [
        "AssignDoctor",
        "ReserveICUBed",
    ]
    assert response.execution is not None
    assert response.execution.effects_applied

    event_result = agent.process_event(
        EnvironmentEvent(
            event_id="E1",
            type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
            timestamp=datetime.now(),
            entity_id="ICU1",
        )
    )
    assert event_result.replanned is True
    assert event_result.plan is None
    assert event_result.errors
