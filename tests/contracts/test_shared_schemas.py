from datetime import datetime

from emergency_agent.shared.schemas.patient import Patient
from emergency_agent.shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from emergency_agent.shared.schemas.resource import HospitalResource, ResourceType


def test_patient_schema_defaults() -> None:
    patient = Patient(id="P1", age=72)
    assert patient.status.value == "waiting"
    assert patient.assigned_resource_ids == []


def test_resource_schema() -> None:
    resource = HospitalResource(id="ICU1", type=ResourceType.ICU_BED)
    assert resource.available is True


def test_environment_event_schema() -> None:
    event = EnvironmentEvent(
        event_id="E1",
        type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
        timestamp=datetime.now(),
        entity_id="ICU1",
    )
    assert event.payload == {}
