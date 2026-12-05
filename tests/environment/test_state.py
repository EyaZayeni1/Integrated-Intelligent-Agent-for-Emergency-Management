"""Environment queries and updates: revision, links, capacity, lifecycle."""

from datetime import datetime

import pytest

from environment.state import LOW_SYSTOLIC_BP_THRESHOLD, Environment
from environment.validation import EnvironmentValidationError
from reasoning.conversion import LOW_SYSTOLIC_PRESSURE_THRESHOLD
from shared.results import ResultStatus
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import PatientStatus

from .conftest import FIXED_NOW
from .helpers import reading


# --- Queries ----------------------------------------------------------------


def test_queries_on_initial_scenario(env) -> None:
    assert [p.id for p in env.list_patients()] == ["P1", "P2", "P3"]
    assert len(env.list_patients("waiting")) == 3
    assert env.list_patients(PatientStatus.UNDER_TREATMENT) == []
    assert env.get_patient("P1").age == 72
    assert [r.id for r in env.available_resources("emergency_bed")] == ["EB1", "EB2"]
    assert [s.id for s in env.available_staff(specialty="cardiology")] == ["D1"]
    assert [s.id for s in env.available_staff(role="doctor")] == ["D1", "D2"]


def test_queries_return_copies(env) -> None:
    env.get_patient("P1").symptoms.append("fever")
    env.get_snapshot().patients.clear()
    assert env.get_patient("P1").symptoms == ["chest_pain", "shortness_of_breath"]
    assert len(env.get_snapshot().patients) == 3


def test_unknown_id_gives_clear_error(env) -> None:
    with pytest.raises(EnvironmentValidationError, match="Unknown patient 'P99'"):
        env.get_patient("P99")


def test_vitals_series_is_sorted_oldest_first(env) -> None:
    series = env.vitals_series("P1")
    assert [m.heart_rate for m in series] == [105, 112, 118, 125, 132]
    assert [m.systolic_blood_pressure for m in series] == [110, 105, 98, 90, 84]
    assert [m.oxygen_saturation for m in series] == [95, 93, 91, 89, 87]
    assert series == sorted(series, key=lambda m: m.timestamp)


def test_latest_vitals_and_low_bp(env) -> None:
    latest = env.latest_vitals("P1")
    assert (latest.systolic_blood_pressure, latest.oxygen_saturation, latest.temperature_celsius) == (84, 87.0, 39.0)
    assert env.low_bp("P1") is True
    assert env.low_bp("P2") is False
    env.add_patient({"id": "P4", "age": 50})
    assert env.latest_vitals("P4") is None
    assert env.low_bp("P4") is None


def test_low_bp_threshold_mirrors_m2() -> None:
    assert LOW_SYSTOLIC_BP_THRESHOLD == LOW_SYSTOLIC_PRESSURE_THRESHOLD == 90


def test_low_bp_boundary(env) -> None:
    env.record_vitals("P2", reading(30, bp=90))
    assert env.low_bp("P2") is False  # 90 is not < 90, same as M2's rule
    env.record_vitals("P2", reading(45, bp=89))
    assert env.low_bp("P2") is True


def test_snapshot_latest_vitals_keeps_only_newest_reading(env) -> None:
    trimmed = env.snapshot_latest_vitals()
    full = env.get_snapshot()
    for patient in trimmed.patients:
        assert len(patient.physiological_history) == 1
    assert trimmed.patients[0].physiological_history[0] == full.patients[0].physiological_history[-1]
    assert len(full.patients[0].physiological_history) == 5  # untouched
    assert trimmed.revision == full.revision


# --- Revision and timestamp -------------------------------------------------


def test_every_update_bumps_revision_and_timestamp(env) -> None:
    updates = [
        lambda: env.add_patient({"id": "P4", "age": 60, "symptoms": ["fever"]}),
        lambda: env.record_vitals("P2", reading(30)),
        lambda: env.set_resource_available("ICU1", False),
        lambda: env.set_resource_available("ICU1", True),
        lambda: env.set_staff_available("D2", False),
        lambda: env.set_staff_available("D2", True),
        lambda: env.assign("P3", staff_id="D2", resource_id="EB2"),
        lambda: env.release("P3", resource_id="EB2"),
        lambda: env.change_patient_status("P3", "discharged"),
    ]
    for expected, update in enumerate(updates, start=2):
        snapshot = update()
        assert snapshot.revision == expected == env.revision
        assert snapshot.timestamp == FIXED_NOW


def test_explicit_time_is_used(env) -> None:
    at = datetime(2026, 1, 1, 9, 45)
    assert env.set_resource_available("EB1", False, at=at).timestamp == at


def test_rejected_update_changes_nothing(env) -> None:
    before = env.get_snapshot()
    with pytest.raises(EnvironmentValidationError):
        env.assign("P1", staff_id="D1", resource_id="EB99")  # unknown bed
    assert env.get_snapshot() == before  # D1 was NOT assigned half-way


# --- add_patient / record_vitals --------------------------------------------


def test_add_patient(env) -> None:
    env.add_patient({"id": "P4", "age": 81, "symptoms": ["chest_pain"], "physiological_history": [reading(10, bp=76)]})
    assert env.get_patient("P4").status == PatientStatus.WAITING
    assert env.low_bp("P4") is True


def test_add_patient_rejects_duplicate_and_bad_data(env) -> None:
    with pytest.raises(EnvironmentValidationError, match="already exists"):
        env.add_patient({"id": "P1", "age": 30})
    with pytest.raises(EnvironmentValidationError, match="waiting"):
        env.add_patient({"id": "P4", "age": 30, "status": "under_treatment"})
    with pytest.raises(EnvironmentValidationError, match="already be assigned"):
        env.add_patient({"id": "P4", "age": 30, "assigned_staff_ids": ["D1"]})
    with pytest.raises(EnvironmentValidationError, match="Unknown symptom"):
        env.add_patient({"id": "P4", "age": 30, "symptoms": ["headache"]})
    assert env.revision == 1


def test_record_vitals_keeps_history_sorted(env) -> None:
    env.record_vitals("P1", reading(30, bp=80))
    env.record_vitals("P1", reading(5, bp=100))  # late reading, inserted in place
    times = [m.timestamp for m in env.vitals_series("P1")]
    assert times == sorted(times) and len(times) == 7
    assert env.latest_vitals("P1").systolic_blood_pressure == 80


def test_record_vitals_rejections(env) -> None:
    with pytest.raises(EnvironmentValidationError, match="already has a reading"):
        env.record_vitals("P1", reading(0))  # 09:00 exists
    with pytest.raises(EnvironmentValidationError, match="oxygen_saturation"):
        env.record_vitals("P1", reading(30, spo2=40.0))
    with pytest.raises(EnvironmentValidationError, match="Unknown patient"):
        env.record_vitals("P9", reading(30))


# --- assign / release / availability ----------------------------------------


def test_assign_links_both_sides_and_starts_treatment(env) -> None:
    env.assign("P1", staff_id="D1", resource_id="ICU1")
    patient, doctor, icu = env.get_patient("P1"), env.get_staff("D1"), env.get_resource("ICU1")
    assert patient.assigned_staff_ids == ["D1"] and doctor.assigned_patient_ids == ["P1"]
    assert patient.assigned_resource_ids == ["ICU1"] and env.occupants("ICU1") == ["P1"]
    assert patient.status == PatientStatus.UNDER_TREATMENT
    assert icu.available is False  # occupied bed
    assert doctor.available is True  # 1 of 2 patients
    assert env.is_busy("D1") and not env.is_busy("D2")
    assert env.revision == 2  # one update, one revision


def test_doctor_becomes_unavailable_at_capacity(env) -> None:
    env.assign("P1", staff_id="D1")
    env.assign("P2", staff_id="D1")
    assert env.get_staff("D1").available is False
    with pytest.raises(EnvironmentValidationError, match="not available"):
        env.assign("P3", staff_id="D1")
    env.release("P2", staff_id="D1")
    assert env.get_staff("D1").available is True


def test_double_assignment_is_rejected(env) -> None:
    env.assign("P1", staff_id="D1", resource_id="EB1")
    with pytest.raises(EnvironmentValidationError, match="already assigned"):
        env.assign("P1", staff_id="D1")
    with pytest.raises(EnvironmentValidationError, match="not available"):
        env.assign("P2", resource_id="EB1")  # bed occupied by P1
    with pytest.raises(EnvironmentValidationError, match="already occupies bed EB1"):
        env.assign("P1", resource_id="EB2")
    with pytest.raises(EnvironmentValidationError, match="needs a staff_id"):
        env.assign("P1")


def test_atomic_emergency_bed_to_icu_transfer_preserves_staff_assignment(env) -> None:
    env.assign("P1", staff_id="D2", resource_id="EB1")
    revision = env.revision
    result = env.apply_event(
        EnvironmentEvent(
            event_id="EVT-P1-ICU-TRANSFER",
            type=EnvironmentEventType.RESOURCE_ASSIGNED,
            timestamp=FIXED_NOW,
            entity_id="P1",
            payload={
                "patient_id": "P1",
                "resource_id": "ICU1",
                "release_resource_id": "EB1",
            },
            source="agent",
        )
    )

    assert result.status is ResultStatus.OK
    patient = env.get_patient("P1")
    assert patient.assigned_staff_ids == ["D2"]
    assert patient.assigned_resource_ids == ["ICU1"]
    assert env.get_staff("D2").assigned_patient_ids == ["P1"]
    assert env.occupants("EB1") == []
    assert env.occupants("ICU1") == ["P1"]
    assert env.get_resource("EB1").available is True
    assert env.get_resource("ICU1").available is False
    assert patient.status == PatientStatus.UNDER_TREATMENT
    assert result.data.revision == revision + 1


def test_failed_atomic_bed_transfer_keeps_original_assignment(env) -> None:
    env.assign("P1", staff_id="D2", resource_id="EB1")
    env.set_resource_available("ICU1", False)
    before = env.get_snapshot()
    result = env.apply_event(
        EnvironmentEvent(
            event_id="EVT-P1-ICU-TRANSFER-UNAVAILABLE",
            type=EnvironmentEventType.RESOURCE_ASSIGNED,
            timestamp=FIXED_NOW,
            entity_id="P1",
            payload={
                "patient_id": "P1",
                "resource_id": "ICU1",
                "release_resource_id": "EB1",
            },
            source="agent",
        )
    )

    assert result.status is ResultStatus.INVALID
    assert env.get_snapshot() == before


def test_release_returns_patient_to_waiting_when_nothing_left(env) -> None:
    env.assign("P1", staff_id="D1", resource_id="ICU1")
    env.release("P1", resource_id="ICU1")
    assert env.get_patient("P1").status == PatientStatus.UNDER_TREATMENT  # still has D1
    assert env.get_resource("ICU1").available is True
    env.release("P1", staff_id="D1")
    assert env.get_patient("P1").status == PatientStatus.WAITING
    assert env.get_staff("D1").assigned_patient_ids == []
    with pytest.raises(EnvironmentValidationError, match="not assigned"):
        env.release("P1", staff_id="D1")


def test_out_of_service_is_distinct_from_occupied(env) -> None:
    env.assign("P1", resource_id="ICU1")
    env.set_resource_available("ICU1", False)  # breaks while occupied
    env.release("P1", resource_id="ICU1")
    assert env.get_resource("ICU1").available is False  # still out of service
    env.set_resource_available("ICU1", True)
    assert env.get_resource("ICU1").available is True


def test_cannot_make_full_resource_available(env) -> None:
    env.assign("P1", resource_id="EB1")
    with pytest.raises(EnvironmentValidationError, match="at capacity"):
        env.set_resource_available("EB1", True)


def test_staff_out_of_service_cannot_be_assigned(env) -> None:
    env.set_staff_available("D1", False)
    assert [s.id for s in env.available_staff()] == ["D2"]
    with pytest.raises(EnvironmentValidationError, match="not available"):
        env.assign("P1", staff_id="D1")


def test_loading_a_state_detects_out_of_service(state) -> None:
    state.resources[0].available = False  # ICU1 unavailable and empty
    env = Environment(state)
    env.assign("P1", resource_id="EB1")
    env.release("P1", resource_id="EB1")
    assert env.get_resource("ICU1").available is False


# --- change_patient_status ---------------------------------------------------


def test_discharge_frees_staff_and_resources(env) -> None:
    env.assign("P1", staff_id="D1", resource_id="ICU1")
    env.change_patient_status("P1", "transferred")
    assert env.get_patient("P1").assigned_staff_ids == []
    assert env.get_patient("P1").assigned_resource_ids == []
    assert env.get_staff("D1").assigned_patient_ids == []
    assert env.get_resource("ICU1").available is True
    with pytest.raises(EnvironmentValidationError, match="cannot go from transferred"):
        env.change_patient_status("P1", "waiting")


def test_status_rules(env) -> None:
    with pytest.raises(EnvironmentValidationError, match="Unknown status"):
        env.change_patient_status("P1", "in_treatment")
    with pytest.raises(EnvironmentValidationError, match="cannot go from waiting to waiting"):
        env.change_patient_status("P1", "waiting")
    env.assign("P1", staff_id="D1")
    with pytest.raises(EnvironmentValidationError, match="Release"):
        env.change_patient_status("P1", "waiting")
    env.change_patient_status("P2", "discharged")
    with pytest.raises(EnvironmentValidationError, match="vitals are no longer"):
        env.record_vitals("P2", reading(30))
