"""Validation rules: vocabularies, ranges, ids, links and capacities."""

import pytest

from environment.validation import (
    KNOWN_SYMPTOMS,
    EnvironmentValidationError,
    validate_measurement,
    validate_patient,
    validate_resource,
    validate_staff,
    validate_state,
)
from shared.schemas.patient import Patient, PhysiologicalMeasurement
from shared.schemas.resource import HospitalResource
from shared.schemas.staff import MedicalStaff

from .helpers import reading


def test_scenario_is_valid(state) -> None:
    validate_state(state)  # does not raise


def test_m2_symptom_vocabulary_is_accepted() -> None:
    assert {"chest_pain", "shortness_of_breath", "abdominal_pain", "fever"} <= KNOWN_SYMPTOMS


@pytest.mark.parametrize("symptom", ["Chest_Pain", "chest pain", "chest-pain", "headache"])
def test_bad_symptoms_are_rejected(symptom) -> None:
    with pytest.raises(EnvironmentValidationError) as error:
        validate_patient(Patient(id="P9", age=40, symptoms=[symptom]))
    assert error.value.field == "symptoms"


@pytest.mark.parametrize(
    "field, value",
    [
        ("heart_rate", 19),
        ("heart_rate", 251),
        ("systolic_blood_pressure", 39),
        ("systolic_blood_pressure", 261),
        ("oxygen_saturation", 49.9),
        ("oxygen_saturation", 100.1),
        ("temperature_celsius", 29.9),
        ("temperature_celsius", 45.1),
    ],
)
def test_vitals_out_of_range_are_rejected(field, value) -> None:
    data = reading(0)
    data[field] = value
    with pytest.raises(EnvironmentValidationError, match=field):
        validate_measurement(PhysiologicalMeasurement(**data))


def test_vitals_on_range_limits_are_accepted() -> None:
    validate_measurement(PhysiologicalMeasurement(**reading(0, hr=20, bp=260, spo2=100.0, temp=30.0)))


@pytest.mark.parametrize("age", [-1, 121])
def test_age_out_of_range(age) -> None:
    with pytest.raises(EnvironmentValidationError, match="Age"):
        validate_patient(Patient(id="P9", age=age))


def test_patient_id_convention() -> None:
    with pytest.raises(EnvironmentValidationError, match="P1"):
        validate_patient(Patient(id="patient-9", age=40))


def test_staff_role_and_id_convention() -> None:
    with pytest.raises(EnvironmentValidationError, match="Role"):
        validate_staff(MedicalStaff(id="D9", name="X", role="surgeon", specialty="general"))
    with pytest.raises(EnvironmentValidationError, match="D1"):
        validate_staff(MedicalStaff(id="X9", name="X", role="doctor", specialty="general"))
    validate_staff(MedicalStaff(id="N1", name="Nurse", role="nurse", specialty="general"))


def test_resource_id_convention_and_unused_field() -> None:
    with pytest.raises(EnvironmentValidationError, match="EB1"):
        validate_resource(HospitalResource(id="BED1", type="emergency_bed"))
    with pytest.raises(EnvironmentValidationError, match="compatible_patient_ids"):
        validate_resource(HospitalResource(id="EB9", type="emergency_bed", compatible_patient_ids=["P1"]))


def test_duplicate_ids_are_rejected(state) -> None:
    state.patients.append(state.patients[0].model_copy())
    with pytest.raises(EnvironmentValidationError, match="Duplicate"):
        validate_state(state)


def test_one_sided_link_is_rejected(state) -> None:
    state.patients[0].assigned_staff_ids.append("D1")  # D1 does not list P1
    with pytest.raises(EnvironmentValidationError, match="one-sided"):
        validate_state(state)


def test_link_to_unknown_entity_is_rejected(state) -> None:
    state.patients[0].assigned_resource_ids.append("EB99")
    with pytest.raises(EnvironmentValidationError, match="unknown resource"):
        validate_state(state)


def test_bed_capacity_is_checked(state) -> None:
    state.patients[0].assigned_resource_ids.append("EB1")
    state.patients[1].assigned_resource_ids.append("EB1")
    with pytest.raises(EnvironmentValidationError, match="capacity"):
        validate_state(state)


def test_bad_constraint_value_is_rejected(state) -> None:
    state.constraints["max_patients_per_doctor"] = 0
    with pytest.raises(EnvironmentValidationError, match="positive integer"):
        validate_state(state)
