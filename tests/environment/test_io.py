"""JSON load/save and the structured (form / CLI) input interface."""

import pytest

from environment.io import (
    DEFAULT_SCENARIO,
    load_environment,
    load_state,
    main,
    measurement_from_input,
    patient_from_input,
    save_state,
)
from environment.validation import EnvironmentValidationError
from shared.schemas.environment import EnvironmentState


def test_scenario_is_a_complete_environment_state(state) -> None:
    assert isinstance(state, EnvironmentState)
    assert state.revision == 1 and state.timestamp is not None
    assert [p.id for p in state.patients] == ["P1", "P2", "P3"]
    assert [(s.id, s.specialty.value) for s in state.staff] == [("D1", "cardiology"), ("D2", "general")]
    assert [(r.id, r.type.value) for r in state.resources] == [
        ("ICU1", "icu_bed"), ("EB1", "emergency_bed"), ("EB2", "emergency_bed"),
    ]
    assert state.objectives and state.constraints["max_patients_per_doctor"] == 2
    for patient in state.patients:
        assert len(patient.physiological_history) == 5  # complete readings


def test_save_then_load_round_trip(env, tmp_path) -> None:
    env.assign("P1", staff_id="D1", resource_id="ICU1")
    path = tmp_path / "saved.json"
    save_state(env.get_snapshot(), path)
    assert load_state(path) == env.get_snapshot()
    assert '"timestamp": "2026-01-01T08:00:00"' in path.read_text(encoding="utf-8")


def test_load_rejects_invalid_file(tmp_path) -> None:
    bad = DEFAULT_SCENARIO.read_text(encoding="utf-8").replace('"fever"', '"Fever"')
    path = tmp_path / "bad.json"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(EnvironmentValidationError, match="snake_case"):
        load_state(path)


def test_friendly_patient_input() -> None:
    patient = patient_from_input(
        {"id": "p4", "age": "81", "symptoms": "Chest pain, shortness-of-breath",
         "vitals": {"HR": 140, "bp": 78, "SpO2": 82, "temp": 38.6}}
    )
    assert patient.id == "P4" and patient.age == 81
    assert patient.symptoms == ["chest_pain", "shortness_of_breath"]
    vitals = patient.physiological_history[0]
    assert (vitals.heart_rate, vitals.systolic_blood_pressure, vitals.oxygen_saturation) == (140, 78, 82.0)


def test_friendly_input_errors() -> None:
    with pytest.raises(EnvironmentValidationError, match="Unknown vital"):
        measurement_from_input({"pulse": 80})
    with pytest.raises(EnvironmentValidationError, match="temperature_celsius"):
        measurement_from_input({"hr": 80, "bp": 120, "spo2": 98, "temp": 50})


def test_cli_show_and_update(tmp_path, capsys) -> None:
    out = tmp_path / "after.json"
    assert main(["--out", str(out), "resource-unavailable", "ICU1"]) == 0
    assert "ICU1 icu_bed        available=False" in capsys.readouterr().out
    assert load_environment(out).revision == 2
    assert main(["add-patient", "P4", "50", "--symptoms", "headache"]) == 1
    assert "Unknown symptom" in capsys.readouterr().out


def test_cli_replay(capsys) -> None:
    assert main(["replay"]) == 0
    assert "revision=4" in capsys.readouterr().out
