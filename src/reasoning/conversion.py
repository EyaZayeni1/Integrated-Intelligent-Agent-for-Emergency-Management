"""Convert shared environment and prediction schemas into logical facts."""

from collections import defaultdict

from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact, InferenceStep
from shared.schemas.prediction import RiskPrediction

from .knowledge_base import KnowledgeBase


def environment_facts(snapshot: EnvironmentState) -> list[Fact]:
    """Create asserted facts from an environment snapshot."""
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
    probability_threshold: float,
) -> tuple[KnowledgeBase, list[InferenceStep]]:
    """Build a fresh knowledge base and trace prediction selection."""
    kb = KnowledgeBase()
    for fact in environment_facts(snapshot):
        kb.add_fact(fact, source="asserted")

    grouped: dict[tuple[str, str], list[RiskPrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[(prediction.patient_id, prediction.source.value)].append(prediction)

    trace: list[InferenceStep] = []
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
                        f"{source.upper()} prediction for {patient_id} "
                        f"superseded by a newer generated_at value"
                    ),
                )
            )

        if latest.probability < probability_threshold:
            trace.append(
                InferenceStep(
                    step=len(trace) + 1,
                    operation="prediction_ignored",
                    details=(
                        f"{source.upper()}_Risk({patient_id},"
                        f"{latest.risk_level.value}) probability "
                        f"{latest.probability} is below threshold "
                        f"{probability_threshold}"
                    ),
                )
            )
            continue

        fact = Fact(
            predicate=f"{source.upper()}_Risk",
            arguments=[patient_id, latest.risk_level.value],
        )
        kb.add_fact(fact, source=source)
        trace.append(
            InferenceStep(
                step=len(trace) + 1,
                operation="prediction_fact",
                details=(
                    f"{fact.predicate}({', '.join(fact.arguments)}) "
                    f"from {latest.model_name} probability "
                    f"{latest.probability}"
                ),
                derived_fact=fact,
            )
        )

    return kb, trace
