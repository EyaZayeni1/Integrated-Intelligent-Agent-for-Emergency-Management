"""Standalone demonstration of the logical reasoning service."""

from datetime import datetime, timedelta

from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact
from shared.schemas.patient import (
    Patient,
    PatientStatus,
    PhysiologicalMeasurement,
    RiskLevel,
)
from shared.schemas.prediction import PredictionSource, RiskPrediction
from shared.schemas.resource import HospitalResource, ResourceType
from shared.schemas.staff import MedicalStaff, StaffSpecialty

from .conversion import environment_facts
from .parser import format_atom, parse_atom
from .service import ReasoningService
from .unification import apply_subst, unify


def _measurement(
    heart_rate: int,
    systolic_blood_pressure: int,
    oxygen_saturation: float,
    temperature_celsius: float,
    timestamp: datetime,
) -> PhysiologicalMeasurement:
    return PhysiologicalMeasurement(
        timestamp=timestamp,
        heart_rate=heart_rate,
        systolic_blood_pressure=systolic_blood_pressure,
        oxygen_saturation=oxygen_saturation,
        temperature_celsius=temperature_celsius,
    )


def _scenario(now: datetime, full_recovery: bool = False) -> EnvironmentState:
    if full_recovery:
        p1_pressure, p1_oxygen, p1_temperature = 120, 98.0, 37.0
    else:
        p1_pressure, p1_oxygen, p1_temperature = 85, 88.0, 37.0

    return EnvironmentState(
        state_id="ED-REASONING-DEMO",
        revision=1,
        timestamp=now,
        patients=[
            Patient(
                id="P1",
                age=72,
                symptoms=["chest_pain", "shortness_of_breath"],
                status=PatientStatus.WAITING,
                physiological_history=[
                    _measurement(
                        110,
                        p1_pressure,
                        p1_oxygen,
                        p1_temperature,
                        now,
                    )
                ],
            ),
            Patient(
                id="P2",
                age=45,
                symptoms=["moderate_fever"],
                status=PatientStatus.WAITING,
                physiological_history=[
                    _measurement(82, 120, 98.0, 38.0, now)
                ],
            ),
            Patient(
                id="P3",
                age=30,
                symptoms=["abdominal_pain"],
                status=PatientStatus.WAITING,
                physiological_history=[
                    _measurement(75, 120, 99.0, 37.0, now)
                ],
            ),
        ],
        staff=[
            MedicalStaff(
                id="D-CARDIO",
                name="Cardiology Doctor",
                role="doctor",
                specialty=StaffSpecialty.CARDIOLOGY,
            ),
            MedicalStaff(
                id="D-GENERAL",
                name="General Doctor",
                role="doctor",
                specialty=StaffSpecialty.GENERAL,
            ),
        ],
        resources=[
            HospitalResource(id="ER1", type=ResourceType.EMERGENCY_BED),
            HospitalResource(id="ER2", type=ResourceType.EMERGENCY_BED),
            HospitalResource(id="ICU1", type=ResourceType.ICU_BED),
        ],
    )


def _prediction(
    patient_id: str,
    source: PredictionSource,
    level: RiskLevel,
    probability: float,
    generated_at: datetime,
) -> RiskPrediction:
    return RiskPrediction(
        patient_id=patient_id,
        source=source,
        risk_level=level,
        probability=probability,
        model_name=f"demo_{source.value}",
        model_version="1",
        generated_at=generated_at,
    )


def _unify_atoms(first: str, second: str) -> dict[str, str] | None:
    first_predicate, first_arguments = parse_atom(first)
    second_predicate, second_arguments = parse_atom(second)
    if first_predicate != second_predicate:
        return None
    if len(first_arguments) != len(second_arguments):
        return None

    substitution: dict[str, str] = {}
    for left, right in zip(first_arguments, second_arguments):
        updated = unify(
            apply_subst(left, substitution),
            apply_subst(right, substitution),
            substitution,
        )
        if updated is None:
            return None
        substitution = updated
    return substitution


def _fact_key(fact: Fact) -> tuple[str, tuple[str, ...]]:
    return fact.predicate, tuple(fact.arguments)


def _show_diff(
    label: str,
    before: list[Fact],
    after: list[Fact],
    patient_id: str,
) -> None:
    before_facts = {
        _fact_key(fact): fact
        for fact in before
        if fact.arguments and fact.arguments[0] == patient_id
    }
    after_facts = {
        _fact_key(fact): fact
        for fact in after
        if fact.arguments and fact.arguments[0] == patient_id
    }
    removed = sorted(set(before_facts) - set(after_facts))
    added = sorted(set(after_facts) - set(before_facts))
    print(f"\n{label}")
    print("  Removed:")
    for key in removed:
        print(f"    {format_atom(key[0], list(key[1]))}")
    print("  Added:")
    for key in added:
        print(f"    {format_atom(key[0], list(key[1]))}")


def main() -> None:
    now = datetime.now()
    initial_snapshot = _scenario(now)
    initial_predictions = [
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.LOW,
            0.55,
            now - timedelta(minutes=2),
        ),
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.HIGH,
            0.87,
            now,
        ),
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.CRITICAL,
            0.91,
            now,
        ),
    ]

    service = ReasoningService()
    initial = service.rebuild(initial_snapshot, initial_predictions)
    if initial.status.value != "ok" or initial.data is None:
        raise RuntimeError(f"Initial reasoning failed: {initial.errors}")

    print("Asserted environment facts:")
    for fact in environment_facts(initial_snapshot):
        print(f"  {format_atom(fact.predicate, fact.arguments)}")

    first_atom = "RequiresSpecialist(?x, cardiology)"
    second_atom = "RequiresSpecialist(P1, cardiology)"
    print("\nUnification examples:")
    print(f"  {first_atom} vs {second_atom} -> {_unify_atoms(first_atom, second_atom)}")
    print(f"  unify('?x', 'P1') -> {unify('?x', 'P1')}")

    print("\nAccepted and ignored predictions:")
    for step in initial.data.trace:
        if step.operation in {"prediction_accepted", "prediction_ignored"}:
            print(f"  {step.operation}: {step.details}")

    print("\nForward-chaining trace:")
    for step in initial.data.trace:
        if step.operation in {
            "unify",
            "apply_rule",
            "negation_as_failure",
            "warning",
        }:
            print(f"  [{step.step}] {step.operation}: {step.details}")

    print("\nResolution proof for RequiresICU(P1):")
    proof = service.query("RequiresICU(P1)")
    if proof.status.value != "ok" or proof.data is None:
        raise RuntimeError(f"Resolution query failed: {proof.errors}")
    print(f"  satisfied: {proof.data.satisfied}")
    for step in proof.data.trace:
        print(f"  [{step.step}] {step.operation}: {step.details}")

    print("\nFailed query RequiresICU(P3):")
    failed = service.query("RequiresICU(P3)")
    if failed.status.value != "ok" or failed.data is None:
        raise RuntimeError(f"Resolution query failed: {failed.errors}")
    print(f"  satisfied: {failed.data.satisfied}")

    print("\nNOT-as-failure example for P2:")
    for step in initial.data.trace:
        if (
            step.operation == "negation_as_failure"
            and "P2" in step.details
        ):
            print(f"  [{step.step}] {step.details}")

    partial_snapshot = _scenario(now)
    partial_predictions = [
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.HIGH,
            0.87,
            now,
        ),
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.MEDIUM,
            0.4,
            now + timedelta(minutes=1),
        ),
    ]
    partial = ReasoningService().rebuild(partial_snapshot, partial_predictions)
    if partial.status.value != "ok" or partial.data is None:
        raise RuntimeError(f"Partial recovery failed: {partial.errors}")
    _show_diff(
        "Scenario A - partial recovery (ML high and abnormal vitals remain)",
        initial.data.conclusions,
        partial.data.conclusions,
        "P1",
    )

    full_snapshot = _scenario(now + timedelta(minutes=2), full_recovery=True)
    full_predictions = [
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.LOW,
            0.7,
            now + timedelta(minutes=2),
        ),
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.MEDIUM,
            0.4,
            now + timedelta(minutes=2),
        ),
    ]
    full = ReasoningService().rebuild(full_snapshot, full_predictions)
    if full.status.value != "ok" or full.data is None:
        raise RuntimeError(f"Full recovery failed: {full.errors}")
    _show_diff(
        "Scenario B - full recovery (predictions and vitals normalized)",
        partial.data.conclusions,
        full.data.conclusions,
        "P1",
    )


if __name__ == "__main__":
    main()
