"""apply_event: one test per event type and payload, plus rejections."""

from datetime import datetime

import pytest

from environment.io import load_events
from shared.errors import ErrorCode
from shared.results import ResultStatus
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType as T

from .helpers import reading

AT = datetime(2026, 1, 1, 9, 50)


def event(kind: T, entity_id: str, payload: dict | None = None, source: str = "interface") -> EnvironmentEvent:
    return EnvironmentEvent(
        event_id=f"E-{kind.value}", type=kind, timestamp=AT,
        entity_id=entity_id, payload=payload or {}, source=source,
    )


def test_patient_added(env) -> None:
    result = env.apply_event(event(T.PATIENT_ADDED, "P4", {"age": 81, "symptoms": ["chest_pain"]}))
    assert result.status == ResultStatus.OK
    assert result.data.revision == 2 and result.data.timestamp == AT
    assert env.get_patient("P4").age == 81


def test_patient_added_id_mismatch(env) -> None:
    result = env.apply_event(event(T.PATIENT_ADDED, "P4", {"id": "P5", "age": 81}))
    assert result.status == ResultStatus.INVALID
    assert result.errors[0].field == "entity_id"


def test_patient_updated_records_vitals(env) -> None:
    result = env.apply_event(event(T.PATIENT_UPDATED, "P1", {"measurement": reading(30, bp=80)}))
    assert result.status == ResultStatus.OK
    assert len(result.data.patients[0].physiological_history) == 6


def test_patient_status_changed(env) -> None:
    result = env.apply_event(event(T.PATIENT_STATUS_CHANGED, "P3", {"status": "discharged"}))
    assert result.status == ResultStatus.OK
    assert env.get_patient("P3").status.value == "discharged"


@pytest.mark.parametrize(
    "kind, entity_id, attribute",
    [
        (T.RESOURCE_UNAVAILABLE, "ICU1", "resource"),
        (T.STAFF_UNAVAILABLE, "D1", "staff"),
    ],
)
def test_unavailable_then_available(env, kind, entity_id, attribute) -> None:
    getter = env.get_resource if attribute == "resource" else env.get_staff
    assert env.apply_event(event(kind, entity_id)).status == ResultStatus.OK
    assert getter(entity_id).available is False
    back = T.RESOURCE_AVAILABLE if attribute == "resource" else T.STAFF_AVAILABLE
    assert env.apply_event(event(back, entity_id)).status == ResultStatus.OK
    assert getter(entity_id).available is True
    assert env.revision == 3


def test_resource_assigned_and_released(env) -> None:
    payload = {"patient_id": "P1", "staff_id": "D1", "resource_id": "ICU1"}
    result = env.apply_event(event(T.RESOURCE_ASSIGNED, "P1", payload, source="agent"))
    assert result.status == ResultStatus.OK
    assert env.occupants("ICU1") == ["P1"]
    result = env.apply_event(event(T.RESOURCE_RELEASED, "P1", payload, source="agent"))
    assert result.status == ResultStatus.OK
    assert env.occupants("ICU1") == [] and env.get_patient("P1").status.value == "waiting"


def test_rejected_events_keep_revision(env) -> None:
    bad_events = [
        (event(T.PATIENT_UPDATED, "P1", {}), ErrorCode.INVALID_INPUT, "payload"),
        (event(T.PATIENT_UPDATED, "P1", {"measurement": {"heart_rate": 80}}), ErrorCode.INVALID_INPUT, "payload"),
        (event(T.PATIENT_STATUS_CHANGED, "P1", {}), ErrorCode.INVALID_INPUT, "payload"),
        (event(T.RESOURCE_UNAVAILABLE, "ICU9"), ErrorCode.INVALID_INPUT, "resource_id"),
        (event(T.STAFF_AVAILABLE, "D9"), ErrorCode.INVALID_INPUT, "staff_id"),
        (event(T.RESOURCE_ASSIGNED, "P1", {"resource_id": "EB1", "staff_id": "D9"}), ErrorCode.INVALID_INPUT, "staff_id"),
    ]
    for bad, code, field in bad_events:
        result = env.apply_event(bad)
        assert result.status == ResultStatus.INVALID, bad
        assert result.data is None
        assert result.errors[0].code == code and result.errors[0].field == field
    assert env.revision == 1


def test_double_assignment_event_is_a_conflict(env) -> None:
    env.apply_event(event(T.RESOURCE_ASSIGNED, "P1", {"resource_id": "EB1"}))
    result = env.apply_event(event(T.RESOURCE_ASSIGNED, "P2", {"patient_id": "P2", "resource_id": "EB1"}))
    assert result.errors[0].code == ErrorCode.CONFLICT


def test_dynamic_scenario_replays(env) -> None:
    events = load_events()
    assert [e.type for e in events] == [T.PATIENT_ADDED, T.RESOURCE_UNAVAILABLE, T.PATIENT_UPDATED]
    assert all(e.source == "interface" for e in events)
    for item in events:
        assert env.apply_event(item).status == ResultStatus.OK
    assert env.revision == 4
    assert env.get_snapshot().timestamp == events[-1].timestamp
    assert env.low_bp("P4") is True
    assert env.get_resource("ICU1").available is False
    assert env.latest_vitals("P1").oxygen_saturation == 85.0
    assert len(env.vitals_series("P1")) == 6
