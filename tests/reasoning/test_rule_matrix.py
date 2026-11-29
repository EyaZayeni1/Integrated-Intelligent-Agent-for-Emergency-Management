import pytest

from reasoning.inference import forward_chain
from reasoning.knowledge_base import KnowledgeBase
from reasoning.parser import parse_atom
from reasoning.resolution import resolution_refutation
from reasoning.rules import build_rules
from shared.schemas.inference import Fact


RULE_CASES = [
    ("R1", ["DL_Risk(P1, critical)"], [], "CriticalRisk(P1)"),
    ("R2", ["ML_Risk(P1, critical)"], [], "CriticalRisk(P1)"),
    ("R3", ["ML_Risk(P1, high)"], [], "HighRisk(P1)"),
    ("R4", ["DL_Risk(P1, high)"], [], "HighRisk(P1)"),
    (
        "R5",
        ["HasSymptom(P1, chest_pain)", "LowBloodPressure(P1)"],
        ["HasSymptom(P1, chest_pain)"],
        "HighRisk(P1)",
    ),
    (
        "R6",
        ["OxygenSaturation(P1, 88)", "LessThan(88, 90)"],
        ["OxygenSaturation(P1, 95)", "LessThan(95, 90)"],
        "HighRisk(P1)",
    ),
    (
        "R7",
        [
            "Temperature(P1, 39)",
            "GreaterEq(39, 39)",
            "HasSymptom(P1, shortness_of_breath)",
        ],
        [
            "Temperature(P1, 38)",
            "GreaterEq(38, 39)",
            "HasSymptom(P1, shortness_of_breath)",
        ],
        "HighRisk(P1)",
    ),
    ("R8", ["HighRisk(P1)"], [], "RequiresUrgentEvaluation(P1)"),
    ("R9", ["CriticalRisk(P1)"], [], "RequiresUrgentEvaluation(P1)"),
    ("R10", ["CriticalRisk(P1)"], [], "RequiresICU(P1)"),
    (
        "R11",
        ["PatientWaiting(P1)"],
        ["PatientWaiting(P1)", "CriticalRisk(P1)"],
        "RequiresEmergencyBed(P1)",
    ),
    (
        "R12",
        ["CriticalRisk(P1)", "HasSymptom(P1, chest_pain)"],
        ["HasSymptom(P1, chest_pain)"],
        "RequiresSpecialist(P1, cardiology)",
    ),
    (
        "R13",
        ["HighRisk(P1)", "HasSymptom(P1, chest_pain)"],
        ["HasSymptom(P1, chest_pain)"],
        "RequiresSpecialist(P1, cardiology)",
    ),
    (
        "R14",
        ["PatientWaiting(P1)"],
        ["PatientWaiting(P1)", "RequiresSpecialist(P1, cardiology)"],
        "RequiresGeneralDoctor(P1)",
    ),
]


def _knowledge_base(atoms: list[str]) -> KnowledgeBase:
    kb = KnowledgeBase()
    for atom in atoms:
        predicate, arguments = parse_atom(atom)
        kb.add_fact(Fact(predicate=predicate, arguments=arguments))
    return kb


def _has_fact(kb: KnowledgeBase, atom: str) -> bool:
    predicate, arguments = parse_atom(atom)
    return kb.has_fact(Fact(predicate=predicate, arguments=arguments))


@pytest.mark.parametrize(
    ("rule_id", "positive_facts", "negative_facts", "conclusion"),
    RULE_CASES,
    ids=[case[0] for case in RULE_CASES],
)
def test_each_rule_fires_and_does_not_fire(
    rule_id: str,
    positive_facts: list[str],
    negative_facts: list[str],
    conclusion: str,
) -> None:
    rule = next(rule for rule in build_rules() if rule.name == rule_id)

    positive_kb = _knowledge_base(positive_facts)
    positive_trace = forward_chain(positive_kb, [rule])
    assert _has_fact(positive_kb, conclusion)
    assert any(
        step.operation == "apply_rule"
        and step.details.startswith(f"{rule_id}:")
        for step in positive_trace
    )
    positive_proof, _ = resolution_refutation(
        _knowledge_base(positive_facts),
        [rule],
        conclusion,
    )
    assert positive_proof is True

    negative_kb = _knowledge_base(negative_facts)
    negative_trace = forward_chain(negative_kb, [rule])
    assert not _has_fact(negative_kb, conclusion)
    assert not any(
        step.operation == "apply_rule"
        and step.details.startswith(f"{rule_id}:")
        for step in negative_trace
    )
    negative_proof, _ = resolution_refutation(
        _knowledge_base(negative_facts),
        [rule],
        conclusion,
    )
    assert negative_proof is False
