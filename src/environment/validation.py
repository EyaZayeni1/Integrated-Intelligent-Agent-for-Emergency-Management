"""Validation rules for the simulated hospital environment (Member 1).

The shared pydantic schemas (shared/schemas/) only check *types*. This module
checks the *meaning* of the data: allowed vocabularies, plausible vital ranges,
identifier conventions and the consistency of patient <-> staff/resource links.

Every problem raises EnvironmentValidationError with a readable message, the
offending field, and an ErrorCode that Environment.apply_event() reports back
inside a ModuleResult.
"""

import re

from shared.errors import ErrorCode
from shared.schemas.environment import EnvironmentState
from shared.schemas.patient import Patient, PhysiologicalMeasurement
from shared.schemas.resource import HospitalResource, ResourceType
from shared.schemas.staff import MedicalStaff


class EnvironmentValidationError(ValueError):
    """An input or update that would make the environment inconsistent."""

    def __init__(
        self,
        message: str,
        field: str | None = None,
        code: ErrorCode = ErrorCode.INVALID_INPUT,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.code = code


# --- Vocabularies -----------------------------------------------------------

# Staff roles. Member 2 derives Doctor(x) from role == "doctor".
ALLOWED_ROLES = {"doctor", "nurse"}

# Symptoms. chest_pain and shortness_of_breath appear in M2's rules
# (reasoning/rules.py, R5/R7/R12/R13); abdominal_pain, fever and
# moderate_fever appear in M2's demo scenario (reasoning/demo.py).
KNOWN_SYMPTOMS = {
    "chest_pain",
    "shortness_of_breath",
    "abdominal_pain",
    "fever",
    "moderate_fever",
}

# lowercase words separated by single underscores, e.g. "chest_pain".
SNAKE_CASE = re.compile(r"^[a-z]+(_[a-z]+)*$")

# --- Plausible ranges (inclusive) -------------------------------------------

AGE_RANGE = (0, 120)
VITAL_RANGES = {
    "heart_rate": (20, 250),  # beats per minute
    "systolic_blood_pressure": (40, 260),  # mmHg
    "oxygen_saturation": (50.0, 100.0),  # percent, 0-100 scale like M2
    "temperature_celsius": (30.0, 45.0),  # degrees Celsius
    "respiratory_rate": (4, 60),  # breaths per minute (optional vital)
}

# --- Identifier conventions -------------------------------------------------

PATIENT_ID = re.compile(r"^P\d+$")  # P1, P2, ...
STAFF_ID_BY_ROLE = {
    "doctor": re.compile(r"^D\d+$"),  # D1, D2, ...
    "nurse": re.compile(r"^N\d+$"),  # N1, N2, ...
}
RESOURCE_ID_BY_TYPE = {
    ResourceType.ICU_BED: re.compile(r"^ICU\d+$"),  # ICU1, ...
    ResourceType.EMERGENCY_BED: re.compile(r"^EB\d+$"),  # EB1, EB2, ...
}

# Resource types that are beds (a patient occupies at most one bed).
BED_TYPES = {ResourceType.ICU_BED, ResourceType.EMERGENCY_BED}

# Default capacities when the scenario's `constraints` does not set them.
DEFAULT_CONSTRAINTS = {"max_patients_per_doctor": 2, "max_patients_per_bed": 1}


# --- Entity checks ----------------------------------------------------------


def _check_range(name: str, value: float, field: str) -> None:
    low, high = VITAL_RANGES[name]
    if not low <= value <= high:
        raise EnvironmentValidationError(
            f"{name} = {value} is outside the allowed range [{low}, {high}].",
            field,
        )


def validate_symptom(symptom: str, field: str = "symptoms") -> None:
    if not SNAKE_CASE.match(symptom):
        raise EnvironmentValidationError(
            f"Symptom {symptom!r} must be lowercase snake_case (e.g. chest_pain).",
            field,
        )
    if symptom not in KNOWN_SYMPTOMS:
        raise EnvironmentValidationError(
            f"Unknown symptom {symptom!r}; allowed: {sorted(KNOWN_SYMPTOMS)}.",
            field,
        )


def validate_measurement(
    measurement: PhysiologicalMeasurement, field: str = "measurement"
) -> None:
    """Check that every vital of one reading is in a plausible range."""
    for name in (
        "heart_rate",
        "systolic_blood_pressure",
        "oxygen_saturation",
        "temperature_celsius",
    ):
        _check_range(name, getattr(measurement, name), f"{field}.{name}")
    if measurement.respiratory_rate is not None:
        _check_range(
            "respiratory_rate",
            measurement.respiratory_rate,
            f"{field}.respiratory_rate",
        )


def validate_patient(patient: Patient) -> None:
    if not PATIENT_ID.match(patient.id):
        raise EnvironmentValidationError(
            f"Patient id {patient.id!r} must look like P1, P2, ...", "id"
        )
    low, high = AGE_RANGE
    if not low <= patient.age <= high:
        raise EnvironmentValidationError(
            f"Age {patient.age} of {patient.id} is outside [{low}, {high}].", "age"
        )
    if len(set(patient.symptoms)) != len(patient.symptoms):
        raise EnvironmentValidationError(
            f"Patient {patient.id} lists the same symptom twice.", "symptoms"
        )
    for symptom in patient.symptoms:
        validate_symptom(symptom)

    timestamps = [m.timestamp for m in patient.physiological_history]
    if len(set(timestamps)) != len(timestamps):
        raise EnvironmentValidationError(
            f"Patient {patient.id} has two vital readings with the same timestamp.",
            "physiological_history",
        )
    for index, measurement in enumerate(patient.physiological_history):
        validate_measurement(measurement, f"physiological_history[{index}]")


def validate_staff(staff: MedicalStaff) -> None:
    if staff.role not in ALLOWED_ROLES:
        raise EnvironmentValidationError(
            f"Role {staff.role!r} of {staff.id} must be one of {sorted(ALLOWED_ROLES)}.",
            "role",
        )
    if not STAFF_ID_BY_ROLE[staff.role].match(staff.id):
        prefix = "D" if staff.role == "doctor" else "N"
        raise EnvironmentValidationError(
            f"A {staff.role} id must look like {prefix}1, {prefix}2, ... "
            f"(got {staff.id!r}).",
            "id",
        )
    # specialty is already restricted to StaffSpecialty by the shared schema.


def validate_resource(resource: HospitalResource) -> None:
    pattern = RESOURCE_ID_BY_TYPE.get(resource.type)
    if pattern is not None and not pattern.match(resource.id):
        raise EnvironmentValidationError(
            f"Resource id {resource.id!r} does not follow the convention for "
            f"{resource.type.value} (ICU1.. for icu_bed, EB1.. for emergency_bed).",
            "id",
        )
    if resource.compatible_patient_ids:
        raise EnvironmentValidationError(
            "compatible_patient_ids is not used by this project; leave it empty.",
            "compatible_patient_ids",
        )


# --- Whole-state checks -----------------------------------------------------


def capacity(state: EnvironmentState, key: str) -> int:
    """Read a capacity rule from state.constraints (or use the default)."""
    value = state.constraints.get(key, DEFAULT_CONSTRAINTS[key])
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise EnvironmentValidationError(
            f"constraints[{key!r}] must be a positive integer.", "constraints"
        )
    return value


def staff_capacity(state: EnvironmentState, staff: MedicalStaff) -> int | None:
    """How many patients a staff member can follow (None = no limit).

    Doctors follow at most `max_patients_per_doctor` patients; nurses are not
    limited in this simulation.
    """
    if staff.role == "doctor":
        return capacity(state, "max_patients_per_doctor")
    return None


def resource_capacity(state: EnvironmentState, resource: HospitalResource) -> int:
    """Beds hold `max_patients_per_bed` patients; other equipment holds one."""
    if resource.type in BED_TYPES:
        return capacity(state, "max_patients_per_bed")
    return 1


def occupants(state: EnvironmentState, resource_id: str) -> list[str]:
    """Patients using a resource (occupancy is derived from the patients)."""
    return [p.id for p in state.patients if resource_id in p.assigned_resource_ids]


def validate_state(state: EnvironmentState) -> None:
    """Validate every entity, unique ids, and two-sided assignment links."""
    for patient in state.patients:
        validate_patient(patient)
    for staff in state.staff:
        validate_staff(staff)
    for resource in state.resources:
        validate_resource(resource)

    all_ids = (
        [p.id for p in state.patients]
        + [s.id for s in state.staff]
        + [r.id for r in state.resources]
    )
    duplicates = sorted({i for i in all_ids if all_ids.count(i) > 1})
    if duplicates:
        raise EnvironmentValidationError(f"Duplicate ids: {duplicates}.", "id")

    staff_by_id = {s.id: s for s in state.staff}
    resources_by_id = {r.id: r for r in state.resources}

    # Patient side -> staff/resource side.
    for patient in state.patients:
        for staff_id in patient.assigned_staff_ids:
            staff = staff_by_id.get(staff_id)
            if staff is None:
                raise EnvironmentValidationError(
                    f"{patient.id} is assigned to unknown staff {staff_id}.",
                    "assigned_staff_ids",
                )
            if patient.id not in staff.assigned_patient_ids:
                raise EnvironmentValidationError(
                    f"Link {patient.id} -> {staff_id} is one-sided: "
                    f"{staff_id}.assigned_patient_ids does not contain {patient.id}.",
                    "assigned_patient_ids",
                )
        beds = 0
        for resource_id in patient.assigned_resource_ids:
            resource = resources_by_id.get(resource_id)
            if resource is None:
                raise EnvironmentValidationError(
                    f"{patient.id} is assigned to unknown resource {resource_id}.",
                    "assigned_resource_ids",
                )
            beds += resource.type in BED_TYPES
        if beds > 1:
            raise EnvironmentValidationError(
                f"{patient.id} occupies more than one bed.", "assigned_resource_ids"
            )

    # Staff side -> patient side, and capacities.
    patients_by_id = {p.id: p for p in state.patients}
    for staff in state.staff:
        for patient_id in staff.assigned_patient_ids:
            patient = patients_by_id.get(patient_id)
            if patient is None or staff.id not in patient.assigned_staff_ids:
                raise EnvironmentValidationError(
                    f"Link {staff.id} -> {patient_id} is one-sided or unknown.",
                    "assigned_patient_ids",
                )
        if len(set(staff.assigned_patient_ids)) != len(staff.assigned_patient_ids):
            raise EnvironmentValidationError(
                f"{staff.id} lists the same patient twice.", "assigned_patient_ids"
            )
        limit = staff_capacity(state, staff)
        if limit is not None and len(staff.assigned_patient_ids) > limit:
            raise EnvironmentValidationError(
                f"{staff.id} follows {len(staff.assigned_patient_ids)} patients, "
                f"more than max_patients_per_doctor ({limit}).",
                "constraints",
            )
    for resource in state.resources:
        users = occupants(state, resource.id)
        limit = resource_capacity(state, resource)
        if len(users) > limit:
            raise EnvironmentValidationError(
                f"{resource.id} is used by {users}, more than its capacity ({limit}).",
                "constraints",
            )
