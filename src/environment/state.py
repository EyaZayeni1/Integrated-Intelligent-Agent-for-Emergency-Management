"""The simulated hospital environment (Member 1).

`Environment` owns one `EnvironmentState` (see shared/schemas/environment.py)
and is the only object allowed to change it. It implements
`shared/contracts/environment_port.py` (get_snapshot, apply_event,
list_patients), so it is a drop-in replacement for mocks.MockEnvironment.

Knowledge-representation choices (see src/environment/README.md):
- Entities: Patient, MedicalStaff, HospitalResource (shared schemas).
- Relations: patient <-> staff links are stored on BOTH sides
  (Patient.assigned_staff_ids and MedicalStaff.assigned_patient_ids);
  patient -> resource links are stored on the patient only
  (Patient.assigned_resource_ids); a resource's occupants are derived.
- `available` means "can be allocated right now". It is False when the
  entity is full (occupied / at capacity) OR out of service.
- Patient lifecycle: waiting -> under_treatment -> transferred | discharged.
- Every successful update increments `revision` and sets `timestamp`, so other
  modules can detect that a plan or allocation built on an older revision is
  stale. A rejected update changes nothing.
"""

from collections.abc import Callable
from datetime import datetime

from pydantic import ValidationError

from shared.errors import ErrorCode, ModuleError
from shared.results import ModuleResult, ResultStatus
from shared.schemas.environment import EnvironmentState
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import Patient, PatientStatus, PhysiologicalMeasurement
from shared.schemas.resource import HospitalResource, ResourceType
from shared.schemas.staff import MedicalStaff, StaffSpecialty

from .validation import (
    BED_TYPES,
    EnvironmentValidationError,
    occupants,
    resource_capacity,
    staff_capacity,
    validate_measurement,
    validate_patient,
    validate_state,
)


# Systolic blood pressure strictly below this value counts as "low BP".
# It mirrors Member 2's LOW_SYSTOLIC_PRESSURE_THRESHOLD in
# reasoning/conversion.py, which feeds rule R5
# (HasSymptom(?x, chest_pain) AND LowBloodPressure(?x) -> HighRisk(?x)).
# tests/environment/test_state.py checks that both values stay equal.
LOW_SYSTOLIC_BP_THRESHOLD = 90

# Which status changes are allowed (lifecycle of a patient).
ALLOWED_STATUS_CHANGES = {
    PatientStatus.WAITING: {
        PatientStatus.UNDER_TREATMENT,
        PatientStatus.TRANSFERRED,
        PatientStatus.DISCHARGED,
    },
    PatientStatus.UNDER_TREATMENT: {
        PatientStatus.WAITING,
        PatientStatus.TRANSFERRED,
        PatientStatus.DISCHARGED,
    },
    PatientStatus.TRANSFERRED: set(),  # final state
    PatientStatus.DISCHARGED: set(),  # final state
}
FINAL_STATUSES = {PatientStatus.TRANSFERRED, PatientStatus.DISCHARGED}


class Environment:
    """Holds the current hospital state and applies validated updates."""

    def __init__(
        self,
        state: EnvironmentState,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        validate_state(state)
        self._state = state.model_copy(deep=True)
        # Sort every vitals history oldest -> newest (a time series for M3).
        for patient in self._state.patients:
            patient.physiological_history.sort(key=lambda m: m.timestamp)
        self._clock = clock
        # Entities switched off with set_*_available(False). This set is what
        # lets us tell "out of service" from "occupied", without adding a
        # field to the shared schema. When loading a state, an unavailable
        # entity that is NOT full must be out of service.
        self._out_of_service: set[str] = {
            entity.id
            for entity in [*self._state.staff, *self._state.resources]
            if not entity.available and not self._is_full(entity)
        }
        # A full entity can never be "available"; enforce it once at load.
        for entity in [*self._state.staff, *self._state.resources]:
            self._refresh_availability(entity)

    # ------------------------------------------------------------------
    # Queries (they never change the state and always return copies)
    # ------------------------------------------------------------------

    def get_snapshot(self) -> EnvironmentState:
        """A full copy of the state, including the whole vitals history."""
        return self._state.model_copy(deep=True)

    def snapshot_latest_vitals(self) -> EnvironmentState:
        """A copy where each patient keeps only their newest vital reading.

        Member 2's conversion.environment_facts() turns EVERY reading into
        facts, so an old low-BP reading would keep LowBloodPressure alive
        after recovery. Give this snapshot to the reasoning module and the
        full get_snapshot() to the prediction module (time series).
        """
        snapshot = self.get_snapshot()
        for patient in snapshot.patients:
            patient.physiological_history = patient.physiological_history[-1:]
        return snapshot

    @property
    def revision(self) -> int:
        return self._state.revision

    def get_patient(self, patient_id: str) -> Patient:
        return self._patient(patient_id).model_copy(deep=True)

    def get_staff(self, staff_id: str) -> MedicalStaff:
        return self._staff(staff_id).model_copy(deep=True)

    def get_resource(self, resource_id: str) -> HospitalResource:
        return self._resource(resource_id).model_copy(deep=True)

    def list_patients(self, status: str | PatientStatus | None = None) -> list[Patient]:
        """All patients, or only those with the given status (e.g. "waiting")."""
        if status is not None:
            status = PatientStatus(status)  # raises ValueError if unknown
        return [
            p.model_copy(deep=True)
            for p in self._state.patients
            if status is None or p.status == status
        ]

    def available_resources(
        self, resource_type: str | ResourceType | None = None
    ) -> list[HospitalResource]:
        """Resources that can be allocated now, optionally of one type."""
        if resource_type is not None:
            resource_type = ResourceType(resource_type)
        return [
            r.model_copy(deep=True)
            for r in self._state.resources
            if r.available and (resource_type is None or r.type == resource_type)
        ]

    def available_staff(
        self,
        specialty: str | StaffSpecialty | None = None,
        role: str | None = None,
    ) -> list[MedicalStaff]:
        """Staff who can take a patient now, optionally filtered."""
        if specialty is not None:
            specialty = StaffSpecialty(specialty)
        return [
            s.model_copy(deep=True)
            for s in self._state.staff
            if s.available
            and (specialty is None or s.specialty == specialty)
            and (role is None or s.role == role)
        ]

    def occupants(self, resource_id: str) -> list[str]:
        """Ids of the patients using a resource (derived, not stored)."""
        self._resource(resource_id)
        return occupants(self._state, resource_id)

    def is_busy(self, staff_id: str) -> bool:
        """A staff member is busy when they follow at least one patient."""
        return bool(self._staff(staff_id).assigned_patient_ids)

    def latest_vitals(self, patient_id: str) -> PhysiologicalMeasurement | None:
        """The newest reading of a patient, or None if there is none."""
        history = self._patient(patient_id).physiological_history
        return history[-1].model_copy() if history else None

    def vitals_series(self, patient_id: str) -> list[PhysiologicalMeasurement]:
        """The whole vitals history, oldest first (input for M3's LSTM/GRU)."""
        history = self._patient(patient_id).physiological_history
        return [m.model_copy() for m in history]

    def low_bp(self, patient_id: str) -> bool | None:
        """True if the newest systolic BP is below 90 mmHg; None if no vitals."""
        latest = self.latest_vitals(patient_id)
        if latest is None:
            return None
        return latest.systolic_blood_pressure < LOW_SYSTOLIC_BP_THRESHOLD

    # ------------------------------------------------------------------
    # Updates. Each one checks everything first, then changes the state,
    # then calls _commit() which bumps revision and timestamp.
    # They return the new snapshot.
    # ------------------------------------------------------------------

    def add_patient(self, patient: Patient | dict, at: datetime | None = None) -> EnvironmentState:
        """A new patient arrives (status waiting, no assignment yet)."""
        patient = Patient.model_validate(patient)
        validate_patient(patient)
        if self._find(patient.id) is not None:
            raise EnvironmentValidationError(
                f"Id {patient.id} already exists.", "id", ErrorCode.CONFLICT
            )
        if patient.status != PatientStatus.WAITING:
            raise EnvironmentValidationError(
                "A newly arrived patient must have status 'waiting'.", "status"
            )
        if patient.assigned_staff_ids or patient.assigned_resource_ids:
            raise EnvironmentValidationError(
                "A newly arrived patient cannot already be assigned; use assign().",
                "assigned_staff_ids",
            )
        patient = patient.model_copy(deep=True)
        patient.physiological_history.sort(key=lambda m: m.timestamp)
        self._state.patients.append(patient)
        return self._commit(at)

    def record_vitals(
        self,
        patient_id: str,
        measurement: PhysiologicalMeasurement | dict,
        at: datetime | None = None,
    ) -> EnvironmentState:
        """Add one vital reading; the history stays sorted oldest -> newest."""
        patient = self._patient(patient_id)
        measurement = PhysiologicalMeasurement.model_validate(measurement)
        validate_measurement(measurement)
        if patient.status in FINAL_STATUSES:
            raise EnvironmentValidationError(
                f"{patient_id} is {patient.status.value}; vitals are no longer recorded.",
                "status",
            )
        if any(m.timestamp == measurement.timestamp for m in patient.physiological_history):
            raise EnvironmentValidationError(
                f"{patient_id} already has a reading at {measurement.timestamp.isoformat()}.",
                "measurement.timestamp",
                ErrorCode.CONFLICT,
            )
        patient.physiological_history.append(measurement.model_copy())
        patient.physiological_history.sort(key=lambda m: m.timestamp)
        return self._commit(at)

    def set_staff_available(
        self, staff_id: str, available: bool, at: datetime | None = None
    ) -> EnvironmentState:
        """Put a staff member back on duty (True) or out of service (False)."""
        staff = self._staff(staff_id)
        self._set_in_service(staff, available)
        return self._commit(at)

    def set_resource_available(
        self, resource_id: str, available: bool, at: datetime | None = None
    ) -> EnvironmentState:
        """Put a resource back in service (True) or out of service (False)."""
        resource = self._resource(resource_id)
        self._set_in_service(resource, available)
        return self._commit(at)

    def assign(
        self,
        patient_id: str,
        staff_id: str | None = None,
        resource_id: str | None = None,
        at: datetime | None = None,
        release_resource_id: str | None = None,
    ) -> EnvironmentState:
        """Assign a staff member and/or a resource to a patient (one revision)."""
        if staff_id is None and resource_id is None:
            raise EnvironmentValidationError(
                "assign() needs a staff_id, a resource_id, or both.", "payload"
            )
        patient = self._patient(patient_id)
        if patient.status in FINAL_STATUSES:
            raise EnvironmentValidationError(
                f"{patient_id} is {patient.status.value} and cannot be assigned.",
                "status",
            )

        # 1. Check everything before changing anything.
        staff = resource = current_resource = None
        if release_resource_id is not None:
            if resource_id is None:
                raise EnvironmentValidationError(
                    "A bed transfer needs both resource_id and release_resource_id.",
                    "payload",
                )
            current_resource = self._resource(release_resource_id)
            target_resource = self._resource(resource_id)
            if (
                release_resource_id not in patient.assigned_resource_ids
                or current_resource.type != ResourceType.EMERGENCY_BED
                or target_resource.type != ResourceType.ICU_BED
                or self._bed_of(patient) != release_resource_id
            ):
                raise EnvironmentValidationError(
                    "Only the patient's current emergency bed can be atomically "
                    "replaced by an ICU bed.",
                    "release_resource_id",
                    ErrorCode.CONFLICT,
                )
        if staff_id is not None:
            staff = self._staff(staff_id)
            if staff_id in patient.assigned_staff_ids:
                raise EnvironmentValidationError(
                    f"{staff_id} is already assigned to {patient_id}.",
                    "staff_id",
                    ErrorCode.CONFLICT,
                )
            if not staff.available:
                raise EnvironmentValidationError(
                    f"{staff_id} is not available (out of service or at capacity).",
                    "staff_id",
                    ErrorCode.CONFLICT,
                )
        if resource_id is not None:
            resource = self._resource(resource_id)
            if resource_id in patient.assigned_resource_ids:
                raise EnvironmentValidationError(
                    f"{resource_id} is already assigned to {patient_id}.",
                    "resource_id",
                    ErrorCode.CONFLICT,
                )
            if not resource.available:
                raise EnvironmentValidationError(
                    f"{resource_id} is not available (occupied or out of service).",
                    "resource_id",
                    ErrorCode.CONFLICT,
                )
            if (
                resource.type in BED_TYPES
                and self._bed_of(patient) is not None
                and release_resource_id is None
            ):
                raise EnvironmentValidationError(
                    f"{patient_id} already occupies bed {self._bed_of(patient)}; "
                    "release it first.",
                    "resource_id",
                    ErrorCode.CONFLICT,
                )

        # 2. Apply: links on both sides, availability, patient status.
        if staff is not None:
            patient.assigned_staff_ids.append(staff.id)
            staff.assigned_patient_ids.append(patient.id)
            self._refresh_availability(staff)
        if resource is not None:
            if current_resource is not None:
                patient.assigned_resource_ids.remove(current_resource.id)
                self._refresh_availability(current_resource)
            patient.assigned_resource_ids.append(resource.id)
            self._refresh_availability(resource)
        if patient.status == PatientStatus.WAITING:
            patient.status = PatientStatus.UNDER_TREATMENT
        return self._commit(at)

    def release(
        self,
        patient_id: str,
        staff_id: str | None = None,
        resource_id: str | None = None,
        at: datetime | None = None,
    ) -> EnvironmentState:
        """Remove an assignment. A patient left with no assignment who is
        still under treatment goes back to 'waiting' so the agent replans."""
        if staff_id is None and resource_id is None:
            raise EnvironmentValidationError(
                "release() needs a staff_id, a resource_id, or both.", "payload"
            )
        patient = self._patient(patient_id)
        if staff_id is not None:
            self._staff(staff_id)
            if staff_id not in patient.assigned_staff_ids:
                raise EnvironmentValidationError(
                    f"{staff_id} is not assigned to {patient_id}.", "staff_id"
                )
        if resource_id is not None:
            self._resource(resource_id)
            if resource_id not in patient.assigned_resource_ids:
                raise EnvironmentValidationError(
                    f"{resource_id} is not assigned to {patient_id}.", "resource_id"
                )

        self._unlink(patient, staff_id, resource_id)
        if (
            patient.status == PatientStatus.UNDER_TREATMENT
            and not patient.assigned_staff_ids
            and not patient.assigned_resource_ids
        ):
            patient.status = PatientStatus.WAITING
        return self._commit(at)

    def change_patient_status(
        self,
        patient_id: str,
        status: str | PatientStatus,
        at: datetime | None = None,
    ) -> EnvironmentState:
        """Move a patient along the lifecycle (see ALLOWED_STATUS_CHANGES).

        Transferring or discharging a patient frees all their staff and
        resources. Going back to 'waiting' requires no current assignment.
        """
        patient = self._patient(patient_id)
        try:
            new_status = PatientStatus(status)
        except ValueError:
            raise EnvironmentValidationError(
                f"Unknown status {status!r}; allowed: "
                f"{[s.value for s in PatientStatus]}.",
                "status",
            ) from None
        if new_status not in ALLOWED_STATUS_CHANGES[patient.status]:
            raise EnvironmentValidationError(
                f"{patient_id} cannot go from {patient.status.value} to "
                f"{new_status.value}.",
                "status",
            )
        has_assignments = bool(patient.assigned_staff_ids or patient.assigned_resource_ids)
        if new_status == PatientStatus.WAITING and has_assignments:
            raise EnvironmentValidationError(
                f"Release {patient_id}'s staff and resources before setting "
                "it back to waiting.",
                "status",
            )

        if new_status in FINAL_STATUSES:
            for staff_id in list(patient.assigned_staff_ids):
                self._unlink(patient, staff_id, None)
            for resource_id in list(patient.assigned_resource_ids):
                self._unlink(patient, None, resource_id)
        patient.status = new_status
        return self._commit(at)

    # ------------------------------------------------------------------
    # Event interface (EnvironmentPort.apply_event)
    # ------------------------------------------------------------------

    def apply_event(self, event: EnvironmentEvent) -> ModuleResult[EnvironmentState]:
        """Translate an EnvironmentEvent into one update (payloads: README).

        The event's timestamp becomes the new state timestamp. On success the
        result is OK with the new snapshot; on failure it is INVALID with a
        ModuleError, and the state and revision are unchanged.
        """
        payload = event.payload
        at = event.timestamp
        kind = EnvironmentEventType
        try:
            if event.type == kind.PATIENT_ADDED:
                data = {"id": event.entity_id, **payload}
                if data["id"] != event.entity_id:
                    raise EnvironmentValidationError(
                        f"entity_id {event.entity_id} differs from payload id {data['id']}.",
                        "entity_id",
                    )
                self.add_patient(data, at)
            elif event.type == kind.PATIENT_UPDATED:
                if "measurement" not in payload:
                    raise EnvironmentValidationError(
                        'patient_updated needs a payload {"measurement": {...}}.',
                        "payload",
                    )
                self.record_vitals(event.entity_id, payload["measurement"], at)
            elif event.type == kind.PATIENT_STATUS_CHANGED:
                if "status" not in payload:
                    raise EnvironmentValidationError(
                        'patient_status_changed needs a payload {"status": "..."}.',
                        "payload",
                    )
                self.change_patient_status(event.entity_id, payload["status"], at)
            elif event.type == kind.RESOURCE_UNAVAILABLE:
                self.set_resource_available(event.entity_id, False, at)
            elif event.type == kind.RESOURCE_AVAILABLE:
                self.set_resource_available(event.entity_id, True, at)
            elif event.type == kind.STAFF_UNAVAILABLE:
                self.set_staff_available(event.entity_id, False, at)
            elif event.type == kind.STAFF_AVAILABLE:
                self.set_staff_available(event.entity_id, True, at)
            elif event.type in (kind.RESOURCE_ASSIGNED, kind.RESOURCE_RELEASED):
                if event.type == kind.RESOURCE_ASSIGNED:
                    self.assign(
                        payload.get("patient_id", event.entity_id),
                        staff_id=payload.get("staff_id"),
                        resource_id=payload.get("resource_id"),
                        at=at,
                        release_resource_id=payload.get("release_resource_id"),
                    )
                else:
                    self.release(
                        payload.get("patient_id", event.entity_id),
                        staff_id=payload.get("staff_id"),
                        resource_id=payload.get("resource_id"),
                        at=at,
                    )
            else:  # pragma: no cover - every enum value is handled above
                raise EnvironmentValidationError(f"Unsupported event {event.type}.", "type")
        except EnvironmentValidationError as error:
            return self._rejected(error.code, error.message, error.field)
        except ValidationError as error:  # malformed payload (pydantic)
            return self._rejected(ErrorCode.INVALID_INPUT, str(error), "payload")
        return ModuleResult(status=ResultStatus.OK, data=self.get_snapshot())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rejected(code: ErrorCode, message: str, field: str | None) -> ModuleResult:
        return ModuleResult(
            status=ResultStatus.INVALID,
            errors=[ModuleError(code=code, message=message, field=field)],
        )

    def _commit(self, at: datetime | None) -> EnvironmentState:
        """Record that the state changed: new revision and timestamp."""
        self._state.revision += 1
        self._state.timestamp = at if at is not None else self._clock()
        return self.get_snapshot()

    def _find(self, entity_id: str):
        for entity in [*self._state.patients, *self._state.staff, *self._state.resources]:
            if entity.id == entity_id:
                return entity
        return None

    def _patient(self, patient_id: str) -> Patient:
        for patient in self._state.patients:
            if patient.id == patient_id:
                return patient
        raise EnvironmentValidationError(f"Unknown patient {patient_id!r}.", "patient_id")

    def _staff(self, staff_id: str) -> MedicalStaff:
        for staff in self._state.staff:
            if staff.id == staff_id:
                return staff
        raise EnvironmentValidationError(f"Unknown staff {staff_id!r}.", "staff_id")

    def _resource(self, resource_id: str) -> HospitalResource:
        for resource in self._state.resources:
            if resource.id == resource_id:
                return resource
        raise EnvironmentValidationError(
            f"Unknown resource {resource_id!r}.", "resource_id"
        )

    def _bed_of(self, patient: Patient) -> str | None:
        for resource_id in patient.assigned_resource_ids:
            if self._resource(resource_id).type in BED_TYPES:
                return resource_id
        return None

    def _is_full(self, entity: MedicalStaff | HospitalResource) -> bool:
        """True when a staff member / resource has reached its capacity."""
        if isinstance(entity, MedicalStaff):
            limit = staff_capacity(self._state, entity)
            return limit is not None and len(entity.assigned_patient_ids) >= limit
        return len(occupants(self._state, entity.id)) >= resource_capacity(
            self._state, entity
        )

    def _refresh_availability(self, entity: MedicalStaff | HospitalResource) -> None:
        """available = in service AND not full."""
        entity.available = entity.id not in self._out_of_service and not self._is_full(entity)

    def _set_in_service(self, entity: MedicalStaff | HospitalResource, in_service: bool) -> None:
        if in_service:
            if self._is_full(entity):
                raise EnvironmentValidationError(
                    f"{entity.id} cannot be made available: it is at capacity. "
                    "Release a patient first.",
                    "available",
                    ErrorCode.CONFLICT,
                )
            self._out_of_service.discard(entity.id)
        else:
            self._out_of_service.add(entity.id)
        self._refresh_availability(entity)

    def _unlink(self, patient: Patient, staff_id: str | None, resource_id: str | None) -> None:
        """Remove one link on both sides and update availability."""
        if staff_id is not None:
            staff = self._staff(staff_id)
            patient.assigned_staff_ids.remove(staff_id)
            staff.assigned_patient_ids.remove(patient.id)
            self._refresh_availability(staff)
        if resource_id is not None:
            patient.assigned_resource_ids.remove(resource_id)
            self._refresh_availability(self._resource(resource_id))
