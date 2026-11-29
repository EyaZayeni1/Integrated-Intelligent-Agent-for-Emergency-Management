"""Convert one simulation snapshot and predictions into logical facts."""

from collections import Counter, defaultdict
from collections.abc import Mapping

from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact, InferenceStep
from shared.schemas.prediction import RiskPrediction

from .knowledge_base import KnowledgeBase


LOW_SYSTOLIC_PRESSURE_THRESHOLD = 90


def environment_facts(snapshot: EnvironmentState) -> list[Fact]:
    """Create asserted facts, using each available physiological reading."""
    facts: list[Fact] = []
    for patient in snapshot.patients:
        facts.append(Fact(predicate="Patient", arguments=[patient.id]))
        facts.append(
            Fact(predicate="Age", arguments=[patient.id, str(patient.age)])
        )
        facts.extend(
            Fact(
                predicate="HasSymptom",
                arguments=[patient.id, symptom],
            )
            for symptom in patient.symptoms
        )
        if patient.status.value == "waiting":
            facts.append(
                Fact(predicate="PatientWaiting", arguments=[patient.id])
            )

        for measurement in patient.physiological_history:
            if (
                measurement.systolic_blood_pressure
                < LOW_SYSTOLIC_PRESSURE_THRESHOLD
            ):
                facts.append(
                    Fact(
                        predicate="LowBloodPressure",
                        arguments=[patient.id],
                    )
                )
            facts.extend(
                [
                    Fact(
                        predicate="OxygenSaturation",
                        arguments=[
                            patient.id,
                            str(measurement.oxygen_saturation),
                        ],
                    ),
                    Fact(
                        predicate="Temperature",
                        arguments=[
                            patient.id,
                            str(measurement.temperature_celsius),
                        ],
                    ),
                ]
            )

    for staff in snapshot.staff:
        if staff.role.lower() == "doctor":
            facts.append(Fact(predicate="Doctor", arguments=[staff.id]))
        facts.append(
            Fact(
                predicate="Specialty",
                arguments=[staff.id, staff.specialty.value],
            )
        )
        if staff.available:
            facts.append(Fact(predicate="Available", arguments=[staff.id]))

    for resource in snapshot.resources:
        if resource.type.value in {"icu_bed", "emergency_bed"}:
            facts.append(Fact(predicate="Bed", arguments=[resource.id]))
        facts.append(
            Fact(
                predicate="Type",
                arguments=[resource.id, resource.type.value],
            )
        )
        if resource.available:
            facts.append(Fact(predicate="Available", arguments=[resource.id]))

    return sorted(
        facts,
        key=lambda fact: (fact.predicate, tuple(fact.arguments)),
    )


def populate_knowledge_base(
    snapshot: EnvironmentState,
    predictions: list[RiskPrediction],
    probability_thresholds: Mapping[str, float],
) -> tuple[KnowledgeBase, list[InferenceStep]]:
    """Build a fresh KB, recording input warnings and prediction decisions."""
    kb = KnowledgeBase()
    trace: list[InferenceStep] = []
    patients_by_id = {patient.id for patient in snapshot.patients}
    patient_counts = Counter(patient.id for patient in snapshot.patients)

    for patient_id, count in sorted(patient_counts.items()):
        if count > 1:
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="warning",
                    details=(
                        f"duplicate patient id {patient_id!r} occurs {count} times"
                    ),
                )
            )
    for patient_id in sorted(
        {
            patient.id
            for patient in snapshot.patients
            if not patient.physiological_history
        }
    ):
        trace.append(
            InferenceStep(
                step=len(trace) + 1,
                operation="warning",
                details=(
                    f"patient {patient_id!r} has no physiological_history; "
                    "vital facts were not created"
                ),
            )
        )

    for fact in environment_facts(snapshot):
        kb.add_fact(fact, source="asserted")

    grouped: dict[tuple[str, str], list[RiskPrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[(prediction.patient_id, prediction.source.value)].append(prediction)

    accepted: dict[str, dict[str, RiskPrediction]] = defaultdict(dict)
    for patient_id, source in sorted(grouped):
        candidates = sorted(
            grouped[(patient_id, source)],
            key=lambda item: (
                item.generated_at,
                item.model_name,
                item.model_version,
                item.risk_level.value,
                item.probability,
            ),
        )
        latest = candidates[-1]
        for prediction in candidates[:-1]:
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="prediction_ignored",
                    details=(
                        f"{source.upper()}_Risk({patient_id},"
                        f"{prediction.risk_level.value}) probability "
                        f"{prediction.probability} ignored: superseded by a "
                        "newer generated_at value"
                    ),
                )
            )

        if patient_id not in patients_by_id:
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="warning",
                    details=(
                        f"prediction for unknown patient_id {patient_id!r} "
                        "was ignored"
                    ),
                )
            )
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="prediction_ignored",
                    details=(
                        f"{source.upper()}_Risk({patient_id},"
                        f"{latest.risk_level.value}) probability "
                        f"{latest.probability} ignored: unknown patient_id"
                    ),
                )
            )
            continue

        threshold = probability_thresholds[latest.risk_level.value]
        if latest.probability < threshold:
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="prediction_ignored",
                    details=(
                        f"{source.upper()}_Risk({patient_id},"
                        f"{latest.risk_level.value}) probability "
                        f"{latest.probability} ignored: below threshold "
                        f"{threshold}"
                    ),
                )
            )
            continue

        fact = Fact(
            predicate=f"{source.upper()}_Risk",
            arguments=[patient_id, latest.risk_level.value],
        )
        kb.add_fact(fact, source=source)
        accepted[patient_id][source] = latest
        trace.append(
            InferenceStep(
                step=len(trace) + 1,
                operation="prediction_accepted",
                details=(
                    f"{fact.predicate}({', '.join(fact.arguments)}) "
                    f"probability {latest.probability} accepted "
                    f"(threshold {threshold})"
                ),
                derived_fact=fact,
            )
        )

    for patient_id, sources in sorted(accepted.items()):
        ml_prediction = sources.get("ml")
        dl_prediction = sources.get("dl")
        if (
            ml_prediction is not None
            and dl_prediction is not None
            and ml_prediction.risk_level != dl_prediction.risk_level
        ):
            ml_level = ml_prediction.risk_level.value
            dl_level = dl_prediction.risk_level.value
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="conflict",
                    details=(
                        f"ML={ml_level}, DL={dl_level}: higher level takes "
                        "precedence"
                    ),
                )
            )

    return kb, trace
