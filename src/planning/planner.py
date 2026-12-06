"""Member 5 planner implementing ``shared/contracts/planning_port.py``.

``generate_plan`` turns the allocation chosen by Member 4 into an ordered list
of actions whose preconditions come from Member 2's conclusions and from the
snapshot. ``validate_plan`` replays that list against a simulated copy of the
environment before it is executed. Both methods return ``ModuleResult`` and
never raise, like the other services in this project.

Educational simulation only: no real medical advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shared.errors import ErrorCode, ModuleError
from shared.results import ModuleResult, ResultStatus
from shared.schemas.allocation import ResourceAllocation
from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import LogicalInferenceResult
from shared.schemas.planning import ActionPlan, PlanningAction, ValidationResult

from .actions import (
    ASSIGN_RESOURCE,
    CHANGE_PATIENT_STATUS,
    ENVIRONMENT_PRECONDITIONS,
    RESOURCE_ACTIONS,
    TRANSFER_TO_ICU,
    atom,
    resource_action,
    staff_action,
    transfer_to_icu_action,
)

# Mirrors Member 1's patient lifecycle (environment/state.py). Kept local so
# the planner depends only on the shared schemas and the planning contract.
ALLOWED_STATUS_CHANGES: dict[str, set[str]] = {
    "waiting": {"under_treatment", "transferred", "discharged"},
    "under_treatment": {"waiting", "transferred", "discharged"},
    "transferred": set(),
    "discharged": set(),
}
FINAL_STATUSES = {"transferred", "discharged"}

_RESOURCE_EFFECTS = {
    predicate
    for _, predicate, _ in RESOURCE_ACTIONS.values()
} | {"ResourceAssigned"}
_STAFF_EFFECTS = {"DoctorAssigned", "NurseAssigned"}
_ASSIGNMENT_EFFECTS = _STAFF_EFFECTS | _RESOURCE_EFFECTS


def _parse_atom(text: str) -> tuple[str, tuple[str, ...]] | None:
    """Split ``Predicate(a,b)`` into its predicate and arguments."""
    if not isinstance(text, str) or "(" not in text or not text.endswith(")"):
        return None
    predicate, _, rest = text.partition("(")
    arguments = tuple(rest[:-1].split(",")) if rest[:-1] else ()
    return predicate, arguments


def _positive_int(value: object, default: int) -> int:
    """Read a capacity from ``EnvironmentState.constraints`` safely."""
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


@dataclass
class _SimState:
    """A minimal simulation of the links/availability a plan can change."""

    statuses: dict[str, str]
    staff_roles: dict[str, str]
    resource_types: dict[str, str]
    capacity: dict[str, int | None]
    patient_staff: dict[str, set[str]]
    patient_resources: dict[str, set[str]]
    staff_patients: dict[str, set[str]]
    resource_patients: dict[str, set[str]]
    out_of_service: set[str]
    trace: list[str] = field(default_factory=list)

    @classmethod
    def from_snapshot(cls, snapshot: EnvironmentState) -> "_SimState":
        statuses = {patient.id: patient.status.value for patient in snapshot.patients}
        patient_staff = {
            patient.id: set(patient.assigned_staff_ids) for patient in snapshot.patients
        }
        patient_resources = {
            patient.id: set(patient.assigned_resource_ids)
            for patient in snapshot.patients
        }
        staff_patients = {
            staff.id: set(staff.assigned_patient_ids) for staff in snapshot.staff
        }
        resource_patients = {
            resource.id: {
                patient.id
                for patient in snapshot.patients
                if resource.id in patient.assigned_resource_ids
            }
            for resource in snapshot.resources
        }

        max_per_doctor = _positive_int(
            snapshot.constraints.get("max_patients_per_doctor", 2), 2
        )
        max_per_bed = _positive_int(
            snapshot.constraints.get("max_patients_per_bed", 1), 1
        )
        capacity: dict[str, int | None] = {}
        staff_roles: dict[str, str] = {}
        resource_types: dict[str, str] = {}
        for staff in snapshot.staff:
            staff_roles[staff.id] = staff.role
            capacity[staff.id] = max_per_doctor if staff.role.lower() == "doctor" else None
        for resource in snapshot.resources:
            resource_types[resource.id] = resource.type.value
            capacity[resource.id] = (
                max_per_bed
                if resource.type.value in {"icu_bed", "emergency_bed"}
                else 1
            )

        out_of_service: set[str] = set()
        for entity in [*snapshot.staff, *snapshot.resources]:
            if not entity.available and len(
                (staff_patients.get(entity.id) or resource_patients.get(entity.id) or set())
            ) < (capacity.get(entity.id) or 0):
                out_of_service.add(entity.id)
        # capacity None means "no limit", so an unavailable nurse is out of service.
        for staff in snapshot.staff:
            if not staff.available and capacity.get(staff.id) is None:
                out_of_service.add(staff.id)

        return cls(
            statuses=statuses,
            staff_roles=staff_roles,
            resource_types=resource_types,
            capacity=capacity,
            patient_staff=patient_staff,
            patient_resources=patient_resources,
            staff_patients=staff_patients,
            resource_patients=resource_patients,
            out_of_service=out_of_service,
        )

    def _occupancy(self, entity_id: str) -> int:
        return max(
            len(self.staff_patients.get(entity_id, ())),
            len(self.resource_patients.get(entity_id, ())),
        )

    def is_available(self, entity_id: str) -> bool:
        if entity_id in self.out_of_service:
            return False
        limit = self.capacity.get(entity_id)
        if limit is None:
            return entity_id in self.capacity
        return self._occupancy(entity_id) < limit

    def check_precondition(
        self,
        precondition: str,
        conclusions: set[tuple[str, tuple[str, ...]]] | None,
    ) -> str | None:
        """Return the unsatisfied precondition text, or None when it holds."""
        parsed = _parse_atom(precondition)
        if parsed is None:
            return f"MalformedPrecondition({precondition})"
        predicate, args = parsed
        if predicate in {"PatientWaiting", "PatientUnderTreatment"}:
            if not args:
                return f"MalformedPrecondition({precondition})"
            expected = "waiting" if predicate == "PatientWaiting" else "under_treatment"
            if self.statuses.get(args[0]) != expected:
                return precondition
            return None
        if predicate in {"Available", "NotAvailable"}:
            if not args:
                return f"MalformedPrecondition({precondition})"
            available = self.is_available(args[0])
            if predicate == "Available" and not available:
                return precondition
            if predicate == "NotAvailable" and available:
                return precondition
            return None
        if predicate == "AssignedResource":
            if len(args) != 2:
                return f"MalformedPrecondition({precondition})"
            if args[1] not in self.patient_resources.get(args[0], set()):
                return precondition
            return None
        if predicate in ENVIRONMENT_PRECONDITIONS:
            return precondition
        # A reasoning fact (RequiresICU, RequiresSpecialist, CriticalRisk, ...).
        # Without a generate_plan call in this session there is no inference
        # context; treat the declared fact as given and say so in the trace.
        if conclusions is None:
            return None
        if (predicate, args) not in conclusions:
            return precondition
        return None

    def apply(self, action: PlanningAction) -> None:
        """Replay one action's effects on the simulated state."""
        for effect in action.effects:
            parsed = _parse_atom(effect)
            if parsed is None:
                continue
            predicate, args = parsed
            if predicate == "PatientResourceReleased" and len(args) == 2:
                patient_id, resource_id = args
                self.patient_resources.setdefault(patient_id, set()).discard(resource_id)
                self.resource_patients.setdefault(resource_id, set()).discard(patient_id)
            elif predicate == "AssignedResource" and len(args) == 2:
                patient_id, resource_id = args
                self.patient_resources.setdefault(patient_id, set()).add(resource_id)
                self.resource_patients.setdefault(resource_id, set()).add(patient_id)
            elif predicate in _STAFF_EFFECTS and len(args) >= 2:
                patient_id, staff_id = args[0], args[1]
                self.patient_staff.setdefault(patient_id, set()).add(staff_id)
                self.staff_patients.setdefault(staff_id, set()).add(patient_id)
            elif predicate in _RESOURCE_EFFECTS and len(args) >= 2:
                patient_id, resource_id = args[0], args[1]
                self.patient_resources.setdefault(patient_id, set()).add(resource_id)
                self.resource_patients.setdefault(resource_id, set()).add(patient_id)
            elif predicate == "PatientStatus" and len(args) >= 2:
                patient_id, target = args[0], args[1]
                self.statuses[patient_id] = target
                if target in FINAL_STATUSES:
                    for staff_id in list(self.patient_staff.get(patient_id, ())):
                        self.staff_patients.get(staff_id, set()).discard(patient_id)
                    self.patient_staff[patient_id] = set()
                    for resource_id in list(self.patient_resources.get(patient_id, ())):
                        self.resource_patients.get(resource_id, set()).discard(patient_id)
                    self.patient_resources[patient_id] = set()

        # Member 1: any assignment moves a waiting patient to under_treatment.
        if action.action_type != CHANGE_PATIENT_STATUS and action.patient_id:
            if self.statuses.get(action.patient_id) == "waiting":
                self.statuses[action.patient_id] = "under_treatment"


class PlanningService:
    """Plan generator/validator. Drop-in replacement for ``MockPlanner``."""

    def __init__(self) -> None:
        # Conclusions are cached per plan id so validate_plan can check
        # reasoning facts without changing the shared PlanningPort signature.
        self._conclusions_by_plan: dict[str, set[tuple[str, tuple[str, ...]]]] = {}

    @staticmethod
    def _error(
        status: ResultStatus,
        code: ErrorCode,
        message: str,
        field: str | None = None,
    ) -> ModuleResult:
        return ModuleResult(
            status=status,
            errors=[ModuleError(code=code, message=message, field=field)],
        )

    @staticmethod
    def _invalid_plan(
        message: str, *, failed_action_index: int | None = None
    ) -> ModuleResult[ValidationResult]:
        return ModuleResult(
            status=ResultStatus.INVALID,
            data=ValidationResult(
                valid=False,
                failed_action_index=failed_action_index,
                unsatisfied_preconditions=[message],
                trace=[message],
            ),
        )

    def generate_plan(
        self,
        snapshot: EnvironmentState,
        allocation: ResourceAllocation,
        inference: LogicalInferenceResult,
    ) -> ModuleResult[ActionPlan]:
        if not isinstance(snapshot, EnvironmentState):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "snapshot must be an EnvironmentState.",
                "snapshot",
            )
        if not isinstance(allocation, ResourceAllocation):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "allocation must be a ResourceAllocation.",
                "allocation",
            )
        if not isinstance(inference, LogicalInferenceResult):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "inference must be a LogicalInferenceResult.",
                "inference",
            )
        if allocation.state_revision != snapshot.revision:
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.STALE_STATE,
                "Allocation revision differs from environment revision.",
                "allocation.state_revision",
            )
        if not allocation.valid:
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "Allocation is marked invalid; cannot plan from it.",
                "allocation.valid",
            )

        conclusions = {
            (fact.predicate, tuple(fact.arguments)) for fact in inference.conclusions
        }
        patients = {patient.id: patient.status.value for patient in snapshot.patients}
        patient_models = {patient.id: patient for patient in snapshot.patients}
        staff = {member.id: member for member in snapshot.staff}
        resources = {item.id: item for item in snapshot.resources}

        actions: list[PlanningAction] = []
        assigned_patients: set[str] = set()
        for assignment in allocation.assignments:
            patient_id = assignment.patient_id
            if patient_id not in patients:
                return self._error(
                    ResultStatus.INVALID,
                    ErrorCode.INVALID_INPUT,
                    f"Unknown patient_id {patient_id!r} in allocation.",
                    "allocation.assignments.patient_id",
                )
            if patients[patient_id] in FINAL_STATUSES:
                return self._error(
                    ResultStatus.INVALID,
                    ErrorCode.CONFLICT,
                    f"Patient {patient_id!r} is {patients[patient_id]}; cannot be assigned.",
                    "allocation.assignments.patient_id",
                )
            if assignment.staff_id:
                member = staff.get(assignment.staff_id)
                if member is None:
                    return self._error(
                        ResultStatus.INVALID,
                        ErrorCode.INVALID_INPUT,
                        f"Unknown staff_id {assignment.staff_id!r} in allocation.",
                        "allocation.assignments.staff_id",
                    )
                spec = staff_action(
                    patient_id,
                    member.id,
                    member.role,
                    patient_already_assigned=(
                        patients[patient_id] != "waiting"
                        or bool(
                            patient_models[patient_id].assigned_staff_ids
                            or patient_models[patient_id].assigned_resource_ids
                            or patient_id in assigned_patients
                        )
                    ),
                )
                actions.append(
                    PlanningAction(
                        action_id=f"A{len(actions) + 1}",
                        action_type=spec.action_type,
                        patient_id=patient_id,
                        staff_id=member.id,
                        preconditions=list(spec.preconditions),
                        effects=list(spec.effects),
                    )
                )
                assigned_patients.add(patient_id)

            if assignment.resource_id:
                resource = resources.get(assignment.resource_id)
                if resource is None:
                    return self._error(
                        ResultStatus.INVALID,
                        ErrorCode.INVALID_INPUT,
                        f"Unknown resource_id {assignment.resource_id!r} in allocation.",
                        "allocation.assignments.resource_id",
                    )
                _, _, requirement_predicate = RESOURCE_ACTIONS.get(
                    resource.type.value, (ASSIGN_RESOURCE, "ResourceAssigned", "")
                )
                # M2 guarantees RequiresICU for a critical patient; ask for it
                # unconditionally so an allocation of an ICU bed to a patient
                # who was not derived critical is caught during validation.
                requirement_available = bool(requirement_predicate) and (
                    requirement_predicate == "RequiresICU"
                    or (requirement_predicate, (patient_id,)) in conclusions
                )
                current_beds = [
                    resources[resource_id]
                    for resource_id in patient_models[patient_id].assigned_resource_ids
                    if resource_id in resources
                    and resources[resource_id].type.value
                    in {"icu_bed", "emergency_bed"}
                ]
                if (
                    resource.type.value == "icu_bed"
                    and current_beds
                    and all(bed.type.value == "emergency_bed" for bed in current_beds)
                ):
                    if not requirement_available:
                        return self._error(
                            ResultStatus.INVALID,
                            ErrorCode.PLAN_NOT_GENERATED,
                            f"RequiresICU({patient_id}) is required for an ICU transfer.",
                            "inference.conclusions",
                        )
                    spec = transfer_to_icu_action(
                        patient_id, current_beds[0].id, resource.id
                    )
                else:
                    spec = resource_action(
                        patient_id,
                        resource.id,
                        resource.type.value,
                        requirement_available=requirement_available,
                    )
                actions.append(
                    PlanningAction(
                        action_id=f"A{len(actions) + 1}",
                        action_type=spec.action_type,
                        patient_id=patient_id,
                        resource_id=resource.id,
                        preconditions=list(spec.preconditions),
                        effects=list(spec.effects),
                    )
                )
                assigned_patients.add(patient_id)

        plan = ActionPlan(
            plan_id=f"PLAN-{allocation.allocation_id}",
            state_revision=snapshot.revision,
            allocation_id=allocation.allocation_id,
            actions=actions,
            valid=True,
            estimated_steps=len(actions),
        )
        self._conclusions_by_plan[plan.plan_id] = conclusions
        return ModuleResult(status=ResultStatus.OK, data=plan)

    def validate_plan(
        self,
        snapshot: EnvironmentState,
        plan: ActionPlan,
    ) -> ModuleResult[ValidationResult]:
        if not isinstance(snapshot, EnvironmentState) or not isinstance(plan, ActionPlan):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "snapshot and plan must be EnvironmentState and ActionPlan.",
            )
        if plan.state_revision != snapshot.revision:
            return self._invalid_plan("StaleStateRevision")
        if not plan.valid:
            return self._invalid_plan("PlanMarkedInvalid")

        conclusions = self._conclusions_by_plan.get(plan.plan_id)
        sim = _SimState.from_snapshot(snapshot)
        trace = [
            f"Simulating {plan.plan_id} at revision {snapshot.revision}"
            + ("" if conclusions is not None else " (no inference context)")
        ]

        for index, action in enumerate(plan.actions):
            unsatisfied = [
                failure
                for failure in (
                    sim.check_precondition(item, conclusions) for item in action.preconditions
                )
                if failure is not None
            ]
            if action.patient_id and action.patient_id not in sim.statuses:
                unsatisfied.append(f"UnknownPatient({action.patient_id})")
            if action.staff_id and action.staff_id not in sim.capacity:
                unsatisfied.append(f"UnknownStaff({action.staff_id})")
            if action.resource_id and action.resource_id not in sim.capacity:
                unsatisfied.append(f"UnknownResource({action.resource_id})")
            if action.staff_id and action.staff_id in sim.patient_staff.get(
                action.patient_id, set()
            ):
                unsatisfied.append(
                    atom("AlreadyAssigned", action.patient_id or "?", action.staff_id)
                )
            if action.resource_id and action.resource_id in sim.patient_resources.get(
                action.patient_id, set()
            ):
                unsatisfied.append(
                    atom("AlreadyAssigned", action.patient_id or "?", action.resource_id)
                )
            if action.action_type == TRANSFER_TO_ICU:
                source_beds = [
                    parsed
                    for effect in action.effects
                    if (parsed := _parse_atom(effect)) is not None
                    and parsed[0] == "PatientResourceReleased"
                ]
                source_bed_id = (
                    source_beds[0][1][1]
                    if len(source_beds) == 1 and len(source_beds[0][1]) == 2
                    else None
                )
                required_preconditions = (
                    {
                        atom("PatientUnderTreatment", action.patient_id),
                        atom("RequiresICU", action.patient_id),
                        atom("Available", action.resource_id),
                        atom("AssignedResource", action.patient_id, source_bed_id),
                    }
                    if action.patient_id is not None
                    and action.resource_id is not None
                    and source_bed_id is not None
                    else set()
                )
                required_effects = (
                    {
                        atom("PatientResourceReleased", action.patient_id, source_bed_id),
                        atom("PatientAssignedToICU", action.patient_id),
                        atom("AssignedResource", action.patient_id, action.resource_id),
                        atom("Available", source_bed_id),
                        atom("NotAvailable", action.resource_id),
                    }
                    if action.patient_id is not None
                    and action.resource_id is not None
                    and source_bed_id is not None
                    else set()
                )
                valid_transfer = (
                    action.patient_id is not None
                    and action.resource_id is not None
                    and sim.resource_types.get(action.resource_id) == "icu_bed"
                    and source_bed_id is not None
                    and source_beds[0][1][0] == action.patient_id
                    and sim.resource_types.get(source_bed_id)
                    == "emergency_bed"
                    and source_bed_id in sim.patient_resources.get(action.patient_id, set())
                    and required_preconditions <= set(action.preconditions)
                    and required_effects <= set(action.effects)
                )
                if not valid_transfer:
                    unsatisfied.append(
                        f"InvalidBedTransfer({action.patient_id or '?'},{action.resource_id or '?'})"
                    )
            elif action.resource_id and sim.resource_types.get(action.resource_id) in {
                "icu_bed",
                "emergency_bed",
            }:
                if any(
                    sim.resource_types.get(resource_id)
                    in {"icu_bed", "emergency_bed"}
                    for resource_id in sim.patient_resources.get(action.patient_id, ())
                ):
                    unsatisfied.append(f"SecondBed({action.patient_id})")

            if unsatisfied:
                trace.append(
                    f"{action.action_id} blocked at step {index + 1}: "
                    + ", ".join(unsatisfied)
                )
                return ModuleResult(
                    status=ResultStatus.INVALID,
                    data=ValidationResult(
                        valid=False,
                        failed_action_index=index,
                        unsatisfied_preconditions=unsatisfied,
                        trace=trace,
                    ),
                )

            sim.apply(action)
            trace.append(f"{action.action_id} {action.action_type} applied")

        return ModuleResult(
            status=ResultStatus.OK,
            data=ValidationResult(valid=True, trace=trace),
        )
