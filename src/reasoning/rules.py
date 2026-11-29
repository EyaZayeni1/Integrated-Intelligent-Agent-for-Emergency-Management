"""Default Horn rules for the emergency-management simulation."""

from shared.schemas.inference import Rule


PROBABILITY_THRESHOLD = 0.8


def build_rules() -> list[Rule]:
    """Return a fresh list of the package's default inference rules."""
    return [
        Rule(
            name="R1",
            premises=["DL_Risk(?x, critical)"],
            conclusion="CriticalRisk(?x)",
        ),
        Rule(
            name="R2",
            premises=["ML_Risk(?x, critical)"],
            conclusion="CriticalRisk(?x)",
        ),
        Rule(
            name="R3",
            premises=["CriticalRisk(?x)"],
            conclusion="RequiresICU(?x)",
        ),
        Rule(
            name="R4",
            premises=["CriticalRisk(?x)"],
            conclusion="RequiresUrgentEvaluation(?x)",
        ),
        Rule(
            name="R5",
            premises=[
                "ML_Risk(?x, high)",
                "HasSymptom(?x, chest_pain)",
            ],
            conclusion="RequiresUrgentEvaluation(?x)",
        ),
        Rule(
            name="R6",
            premises=[
                "HasSymptom(?x, chest_pain)",
                "CriticalRisk(?x)",
            ],
            conclusion="RequiresSpecialist(?x, cardiology)",
        ),
        Rule(
            name="R7",
            premises=["ML_Risk(?x, high)"],
            conclusion="HighRisk(?x)",
        ),
        Rule(
            name="R8",
            premises=["HighRisk(?x)"],
            conclusion="RequiresEmergencyBed(?x)",
        ),
    ]
