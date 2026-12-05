"""Action catalogue for Member 5 (planning).

Action types map one-to-one onto the state changes that Member 1 exposes:

* ``AssignDoctor`` / ``AssignNurse``  -> ``resource_assigned`` event with a
  ``staff_id`` ("patient_id" is the patient, see environment/README.md).
* ``ReserveICUBed`` / ``AssignEmergencyBed`` / ``AssignExaminationRoom`` /
  ``AttachVentilator`` -> ``resource_assigned`` event with a ``resource_id``.
* ``TransferToICU`` -> one atomic ``resource_assigned`` event containing the
  target ICU and the patient's current emergency bed to release.
* ``ChangePatientStatus`` -> ``patient_status_changed`` event, with the target
  status written as the effect ``PatientStatus(<patient>,<status>)``.

Preconditions and effects use the shared fact vocabulary
``Predicate(arg1,arg2,...)``. Two families appear:

* environment facts (``PatientWaiting``, ``PatientUnderTreatment``,
  ``Available``, ``NotAvailable``) that can be checked against a snapshot;
* reasoning facts (``RequiresICU``, ``RequiresEmergencyBed``,
  ``RequiresSpecialist``, ...) produced by Member 2 and handed to the planner
  through ``LogicalInferenceResult.conclusions``.

Educational simulation only: these are not real medical recommendations.
"""

from dataclasses import dataclass

from shared.schemas.resource import ResourceType


ASSIGN_DOCTOR = "AssignDoctor"
ASSIGN_NURSE = "AssignNurse"
RESERVE_ICU_BED = "ReserveICUBed"
ASSIGN_EMERGENCY_BED = "AssignEmergencyBed"
ASSIGN_EXAMINATION_ROOM = "AssignExaminationRoom"
ATTACH_VENTILATOR = "AttachVentilator"
ASSIGN_RESOURCE = "AssignResource"
CHANGE_PATIENT_STATUS = "ChangePatientStatus"
TRANSFER_TO_ICU = "TransferToICU"

# Resource type value -> (action type, effect predicate, reasoning requirement).
RESOURCE_ACTIONS: dict[str, tuple[str, str, str]] = {
    ResourceType.ICU_BED.value: (
        RESERVE_ICU_BED,
        "PatientAssignedToICU",
        "RequiresICU",
    ),
    ResourceType.EMERGENCY_BED.value: (
        ASSIGN_EMERGENCY_BED,
        "PatientAssignedToEmergencyBed",
        "RequiresEmergencyBed",
    ),
    ResourceType.EXAMINATION_ROOM.value: (
        ASSIGN_EXAMINATION_ROOM,
        "PatientAssignedToExaminationRoom",
        "",
    ),
    ResourceType.VENTILATOR.value: (
        ATTACH_VENTILATOR,
        "PatientOnVentilator",
        "",
    ),
}

# Preconditions that describe the simulated environment rather than a logical
# conclusion of the reasoning module.
ENVIRONMENT_PRECONDITIONS = {
    "PatientWaiting",
    "PatientUnderTreatment",
    "AssignedResource",
    "Available",
    "NotAvailable",
}


@dataclass(frozen=True)
class ActionSpec:
    """Preconditions/effects of one catalogue action, before ids are filled."""

    action_type: str
    preconditions: tuple[str, ...]
    effects: tuple[str, ...]


def atom(predicate: str, *arguments: str) -> str:
    """Format a ground fact the way the reasoning module prints atoms."""
    return f"{predicate}({','.join(arguments)})"


def staff_action(
    patient_id: str,
    staff_id: str,
    role: str,
    *,
    patient_already_assigned: bool,
) -> ActionSpec:
    """Assign a doctor or nurse to a patient.

    The first assignment of a waiting patient requires ``PatientWaiting``;
    adding another staff member later requires ``PatientUnderTreatment``.
    Assigning moves a waiting patient to ``under_treatment`` (Member 1).

    ``NotAvailable`` is deliberately *not* listed as an effect: a doctor may
    still be available after one assignment (default capacity is two) and
    nurses have no capacity limit.
    """
    is_doctor = role.lower() == "doctor"
    action_type = ASSIGN_DOCTOR if is_doctor else ASSIGN_NURSE
    assigned_predicate = "DoctorAssigned" if is_doctor else "NurseAssigned"
    patient_predicate = (
        "PatientUnderTreatment" if patient_already_assigned else "PatientWaiting"
    )
    return ActionSpec(
        action_type=action_type,
        preconditions=(
            atom(patient_predicate, patient_id),
            atom("Available", staff_id),
        ),
        effects=(
            atom(assigned_predicate, patient_id, staff_id),
            atom("PatientUnderTreatment", patient_id),
        ),
    )


def status_action(patient_id: str, target_status: str) -> ActionSpec:
    """Move a patient along Member 1's lifecycle.

    The target is recorded as the effect ``PatientStatus(<patient>,<status>)``
    because ``PlanningAction`` has no dedicated status field. Applicability is
    checked by the planner's validator against the allowed lifecycle.
    """
    return ActionSpec(
        action_type=CHANGE_PATIENT_STATUS,
        preconditions=(atom("PatientUnderTreatment", patient_id),),
        effects=(atom("PatientStatus", patient_id, target_status),),
    )


def resource_action(
    patient_id: str,
    resource_id: str,
    resource_type: str,
    *,
    requirement_available: bool = True,
) -> ActionSpec:
    """Reserve/assign one resource.

    ``requirement_available`` says whether the reasoning module actually
    derived the requirement fact for this patient. When it did not, the
    planner still emits the action but does not claim a false precondition;
    validation then checks only the environment facts.

    Beds and equipment hold one patient, so the reservation makes the entity
    unavailable (``NotAvailable``), exactly as Member 1's ``available`` flag
    does once the entity is full.
    """
    action_type, effect_predicate, requirement_predicate = RESOURCE_ACTIONS.get(
        resource_type,
        (ASSIGN_RESOURCE, "ResourceAssigned", ""),
    )
    preconditions: list[str] = []
    if requirement_predicate and requirement_available:
        preconditions.append(atom(requirement_predicate, patient_id))
    preconditions.append(atom("Available", resource_id))
    return ActionSpec(
        action_type=action_type,
        preconditions=tuple(preconditions),
        effects=(
            atom(effect_predicate, patient_id),
            atom("NotAvailable", resource_id),
            atom("PatientUnderTreatment", patient_id),
        ),
    )


def transfer_to_icu_action(
    patient_id: str,
    current_bed_id: str,
    icu_id: str,
) -> ActionSpec:
    """Atomically replace an occupied emergency bed with an available ICU bed."""
    return ActionSpec(
        action_type=TRANSFER_TO_ICU,
        preconditions=(
            atom("PatientUnderTreatment", patient_id),
            atom("RequiresICU", patient_id),
            atom("Available", icu_id),
            atom("AssignedResource", patient_id, current_bed_id),
        ),
        effects=(
            atom("PatientResourceReleased", patient_id, current_bed_id),
            atom("PatientAssignedToICU", patient_id),
            atom("AssignedResource", patient_id, icu_id),
            atom("Available", current_bed_id),
            atom("NotAvailable", icu_id),
            atom("PatientUnderTreatment", patient_id),
        ),
    )
