"""Default logical rules and their project/design rationale."""

from dataclasses import dataclass

from shared.schemas.inference import Rule


PROBABILITY_THRESHOLDS = {
    "critical": 0.8,
    "high": 0.8,
    "medium": 0.0,
    "low": 0.0,
}


@dataclass(frozen=True)
class RuleMetadata:
    """Documentation attached to a shared Rule without changing its schema."""

    rule: Rule
    rationale: str
    source: str


_RULE_METADATA = (
    RuleMetadata(
        Rule(
            name="R1",
            premises=["DL_Risk(?x, critical)"],
            conclusion="CriticalRisk(?x)",
        ),
        "A qualifying DL critical-risk prediction establishes critical risk.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R2",
            premises=["ML_Risk(?x, critical)"],
            conclusion="CriticalRisk(?x)",
        ),
        "A qualifying ML critical-risk prediction establishes critical risk.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R3",
            premises=["ML_Risk(?x, high)"],
            conclusion="HighRisk(?x)",
        ),
        "A qualifying ML high-risk prediction establishes high risk.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R4",
            premises=["DL_Risk(?x, high)"],
            conclusion="HighRisk(?x)",
        ),
        "A qualifying DL high-risk prediction establishes high risk.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R5",
            premises=[
                "HasSymptom(?x, chest_pain)",
                "LowBloodPressure(?x)",
            ],
            conclusion="HighRisk(?x)",
        ),
        "Chest pain with low systolic pressure indicates high simulation risk.",
        "project statement",
    ),
    RuleMetadata(
        Rule(
            name="R6",
            premises=[
                "OxygenSaturation(?x, ?s)",
                "LessThan(?s, 90)",
            ],
            conclusion="HighRisk(?x)",
        ),
        "Oxygen saturation below the stated threshold indicates high risk.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R7",
            premises=[
                "Temperature(?x, ?t)",
                "GreaterEq(?t, 39)",
                "HasSymptom(?x, shortness_of_breath)",
            ],
            conclusion="HighRisk(?x)",
        ),
        "High temperature with shortness of breath indicates high risk.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R8",
            premises=["HighRisk(?x)"],
            conclusion="RequiresUrgentEvaluation(?x)",
        ),
        "High-risk patients require urgent evaluation in the simulation.",
        "project statement",
    ),
    RuleMetadata(
        Rule(
            name="R9",
            premises=["CriticalRisk(?x)"],
            conclusion="RequiresUrgentEvaluation(?x)",
        ),
        "Critical-risk patients require urgent evaluation.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R10",
            premises=["CriticalRisk(?x)"],
            conclusion="RequiresICU(?x)",
        ),
        "Critical-risk patients require an ICU resource.",
        "project statement",
    ),
    RuleMetadata(
        Rule(
            name="R11",
            premises=["PatientWaiting(?x)", "NOT CriticalRisk(?x)"],
            conclusion="RequiresEmergencyBed(?x)",
        ),
        "A waiting patient without a critical-risk proof requires an emergency bed.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R12",
            premises=[
                "CriticalRisk(?x)",
                "HasSymptom(?x, chest_pain)",
            ],
            conclusion="RequiresSpecialist(?x, cardiology)",
        ),
        "Critical-risk patients with chest pain require cardiology specialization.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R13",
            premises=[
                "HighRisk(?x)",
                "HasSymptom(?x, chest_pain)",
            ],
            conclusion="RequiresSpecialist(?x, cardiology)",
        ),
        "High-risk patients with chest pain require cardiology specialization.",
        "design decision",
    ),
    RuleMetadata(
        Rule(
            name="R14",
            premises=[
                "PatientWaiting(?x)",
                "NOT RequiresSpecialist(?x, cardiology)",
            ],
            conclusion="RequiresGeneralDoctor(?x)",
        ),
        "A waiting patient without a cardiology requirement needs a general doctor.",
        "design decision",
    ),
)


def build_rule_metadata() -> tuple[RuleMetadata, ...]:
    """Return immutable metadata for all rules in stable rule-id order."""
    return tuple(
        RuleMetadata(
            rule=item.rule.model_copy(deep=True),
            rationale=item.rationale,
            source=item.source,
        )
        for item in _RULE_METADATA
    )


def build_rules() -> list[Rule]:
    """Return fresh shared Rule objects in stable rule-id order."""
    return [item.rule for item in build_rule_metadata()]
