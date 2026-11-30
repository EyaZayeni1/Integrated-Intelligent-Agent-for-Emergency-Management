from datetime import datetime

from ..shared.errors import ErrorCode, ModuleError
from ..shared.results import ModuleResult, ResultStatus
from ..shared.schemas.environment import EnvironmentState
from ..shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from ..shared.schemas.patient import Patient
from ..shared.schemas.resource import HospitalResource, ResourceType
from ..shared.schemas.staff import MedicalStaff, StaffSpecialty


class MockEnvironment:
    def __init__(self) -> None:
        self._state = EnvironmentState(
            state_id="ED-SIM-001",
            revision=1,
            timestamp=datetime.now(),
            patients=[
                Patient(
                    id="P1",
                    age=72,
                    symptoms=["chest_pain", "shortness_of_breath"],
                )
            ],
            staff=[
                MedicalStaff(
                    id="D1",
                    name="Dr. Cardio",
                    role="doctor",
                    specialty=StaffSpecialty.CARDIOLOGY,
                    available=True,
                )
            ],
            resources=[
                HospitalResource(id="ICU1", type=ResourceType.ICU_BED, available=True),
                HospitalResource(
                    id="BED1",
                    type=ResourceType.EMERGENCY_BED,
                    available=True,
                ),
            ],
            objectives=["prioritize_critical", "avoid_resource_conflicts"],
        )

    def get_snapshot(self) -> EnvironmentState:
        return self._state.model_copy(deep=True)

    def apply_event(self, event: EnvironmentEvent) -> ModuleResult[EnvironmentState]:
        state = self._state.model_copy(deep=True)

        if event.type == EnvironmentEventType.RESOURCE_UNAVAILABLE:
            for resource in state.resources:
                if resource.id == event.entity_id:
                    resource.available = False
                    state.revision += 1
                    state.timestamp = datetime.now()
                    self._state = state
                    return ModuleResult(status=ResultStatus.OK, data=self.get_snapshot())
            return ModuleResult(
                status=ResultStatus.ERROR,
                errors=[
                    ModuleError(
                        code=ErrorCode.INVALID_INPUT,
                        message=f"Unknown resource {event.entity_id}",
                    )
                ],
            )

        if event.type == EnvironmentEventType.RESOURCE_AVAILABLE:
            for resource in state.resources:
                if resource.id == event.entity_id:
                    resource.available = True
                    state.revision += 1
                    state.timestamp = datetime.now()
                    self._state = state
                    return ModuleResult(status=ResultStatus.OK, data=self.get_snapshot())

        if event.type == EnvironmentEventType.PATIENT_ADDED:
            patient = Patient.model_validate(event.payload)
            state.patients.append(patient)
            state.revision += 1
            state.timestamp = datetime.now()
            self._state = state
            return ModuleResult(status=ResultStatus.OK, data=self.get_snapshot())

        state.revision += 1
        state.timestamp = datetime.now()
        self._state = state
        return ModuleResult(status=ResultStatus.OK, data=self.get_snapshot())

    def list_patients(self, status: str | None = None) -> list[Patient]:
        if status is None:
            return list(self._state.patients)
        return [patient for patient in self._state.patients if patient.status.value == status]
