import json
from datetime import datetime, timedelta
from pathlib import Path

from mocks.mock_prediction import MockRiskPredictor
from reasoning.inference import backward_chain, forward_chain
from reasoning.knowledge_base import KnowledgeBase
from reasoning.parser import format_atom, parse_atom
from reasoning.resolution import resolution_refutation
from reasoning.rules import build_rules
from reasoning.service import ReasoningService
from reasoning.unification import apply_subst, unify
from shared.results import ResultStatus
from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact
from shared.schemas.patient import RiskLevel
from shared.schemas.prediction import PredictionSource, RiskPrediction


def _initial_snapshot(include_other_patients: bool = False) -> EnvironmentState:
    scenario_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "scenarios"
        / "initial_scenario.json"
    )
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    scenario["timestamp"] = datetime(2026, 1, 1)
    if include_other_patients:
        scenario["patients"].extend(
            [
                {"id": "P2", "age": 31, "symptoms": [], "status": "waiting"},
                {"id": "P3", "age": 45, "symptoms": [], "status": "waiting"},
            ]
        )
    return EnvironmentState.model_validate(scenario)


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
        model_name="test_model",
        model_version="1",
        generated_at=generated_at,
    )


def _has_fact(facts: list[Fact], predicate: str, *arguments: str) -> bool:
    return any(
        fact.predicate == predicate and fact.arguments == list(arguments)
        for fact in facts
    )


def test_unification_success_failure_and_variable_bindings() -> None:
    assert unify("?x", "P1") == {"?x": "P1"}
    assert unify("P1", "P2") is None
    assert unify("?x", "?y") == {"?x": "?y"}
    assert apply_subst("?x", {"?x": "?y", "?y": "P1"}) == "P1"


def test_unification_repeated_variable_constraint() -> None:
    substitution = unify("?x", "P1")
    assert substitution is not None
    assert unify("?x", "P2", substitution) is None


def test_atom_parser_and_formatter() -> None:
    atom = "HasSymptom(?x, chest_pain)"
    assert parse_atom(atom) == ("HasSymptom", ["?x", "chest_pain"])
    assert format_atom(*parse_atom(atom)) == atom


def test_atom_parser_rejects_malformed_atoms() -> None:
    for atom in ("HasSymptom(?x,)", "HasSymptom(?x chest_pain)", "P(f(x))"):
        try:
            parse_atom(atom)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {atom!r}")


def test_forward_chaining_reaches_fixpoint_without_duplicate_facts() -> None:
    kb = KnowledgeBase()
    kb.add_fact(Fact(predicate="DL_Risk", arguments=["P1", "critical"]), "dl")

    trace = forward_chain(kb, build_rules())

    assert kb.has_fact(Fact(predicate="CriticalRisk", arguments=["P1"]))
    assert kb.has_fact(Fact(predicate="RequiresICU", arguments=["P1"]))
    assert kb.has_fact(Fact(predicate="RequiresUrgentEvaluation", arguments=["P1"]))
    fact_keys = {
        (fact.predicate, tuple(fact.arguments))
        for fact in kb.to_fact_list()
    }
    assert len(kb.to_fact_list()) == len(fact_keys)
    assert any(step.operation == "apply_rule" for step in trace)
    assert backward_chain(kb, build_rules(), "RequiresICU(P1)")
    assert not backward_chain(kb, build_rules(), "RequiresICU(P2)")


def test_resolution_proves_and_refutes_goals() -> None:
    kb = KnowledgeBase()
    kb.add_fact(Fact(predicate="CriticalRisk", arguments=["P1"]))

    proved, proof_trace = resolution_refutation(
        kb,
        build_rules(),
        "RequiresICU(P1)",
    )
    disproved, non_proof_trace = resolution_refutation(
        kb,
        build_rules(),
        "RequiresICU(P2)",
    )

    assert proved is True
    assert proof_trace
    assert all(step.operation == "resolve" for step in proof_trace)
    assert disproved is False
    assert isinstance(non_proof_trace, list)


def test_rebuild_initial_scenario_produces_required_derived_facts() -> None:
    snapshot = _initial_snapshot(include_other_patients=True)
    predictor = MockRiskPredictor()
    predictions = [
        prediction
        for patient in snapshot.patients
        for prediction in predictor.predict_all(patient)
    ]

    result = ReasoningService().rebuild(snapshot, predictions)

    assert result.status == ResultStatus.OK
    assert result.data is not None
    facts = result.data.conclusions
    assert _has_fact(facts, "CriticalRisk", "P1")
    assert _has_fact(facts, "RequiresICU", "P1")
    assert not any(
        fact.predicate in {"CriticalRisk", "RequiresICU"}
        and fact.arguments[0] in {"P2", "P3"}
        for fact in facts
    )
    assert result.data.resolution_used is True
    assert result.data.unification_used is True
    assert [step.step for step in result.data.trace] == list(
        range(1, len(result.data.trace) + 1)
    )


def test_below_threshold_prediction_is_ignored() -> None:
    prediction = _prediction(
        "P1",
        PredictionSource.ML,
        RiskLevel.HIGH,
        0.79,
        datetime(2026, 1, 1),
    )

    result = ReasoningService().rebuild(_initial_snapshot(), [prediction])

    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert not _has_fact(result.data.conclusions, "ML_Risk", "P1", "high")
    assert any(
        step.operation == "prediction_ignored"
        for step in result.data.trace
    )


def test_latest_prediction_wins_for_each_source() -> None:
    start = datetime(2026, 1, 1)
    predictions = [
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.CRITICAL,
            0.91,
            start,
        ),
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.MEDIUM,
            0.90,
            start + timedelta(seconds=1),
        ),
    ]

    result = ReasoningService().rebuild(_initial_snapshot(), predictions)

    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert not _has_fact(result.data.conclusions, "CriticalRisk", "P1")
    assert not _has_fact(result.data.conclusions, "RequiresICU", "P1")
    assert any(
        step.operation == "prediction_fact"
        and "DL_Risk(P1, medium)" in step.details
        for step in result.data.trace
    )


def test_query_ground_variable_and_false_goals() -> None:
    snapshot = _initial_snapshot()
    predictions = MockRiskPredictor().predict_all(snapshot.patients[0])
    service = ReasoningService()
    assert service.rebuild(snapshot, predictions).status == ResultStatus.OK

    true_result = service.query("RequiresICU(P1)")
    false_result = service.query("RequiresICU(P2)")
    variable_result = service.query("RequiresICU(?x)")

    assert true_result.status == ResultStatus.OK
    assert true_result.data is not None and true_result.data.satisfied is True
    assert false_result.status == ResultStatus.OK
    assert false_result.data is not None and false_result.data.satisfied is False
    assert variable_result.status == ResultStatus.OK
    assert variable_result.data is not None and variable_result.data.satisfied is True
    assert _has_fact(variable_result.data.conclusions, "RequiresICU", "P1")
    assert any(
        step.operation == "unify"
        and "?x: P1" in step.details
        for step in variable_result.data.trace
    )


def test_query_before_rebuild_and_invalid_inputs_return_errors() -> None:
    service = ReasoningService()

    not_ready = service.query("Patient(P1)")
    invalid_rebuild = service.rebuild(None, [])  # type: ignore[arg-type]

    assert not_ready.status == ResultStatus.ERROR
    assert not_ready.errors
    assert invalid_rebuild.status == ResultStatus.INVALID
    assert invalid_rebuild.errors
    assert service.rebuild(_initial_snapshot(), []).status == ResultStatus.OK
    invalid_query = service.query("not an atom")
    assert invalid_query.status == ResultStatus.INVALID
    assert invalid_query.errors


def test_rebuild_twice_is_idempotent() -> None:
    snapshot = _initial_snapshot()
    predictions = MockRiskPredictor().predict_all(snapshot.patients[0])
    service = ReasoningService()

    first = service.rebuild(snapshot, predictions)
    second = service.rebuild(snapshot, predictions)

    assert first.status == ResultStatus.OK
    assert second.status == ResultStatus.OK
    assert first.data is not None and second.data is not None
    assert first.data.conclusions == second.data.conclusions
    assert first.data.trace == second.data.trace
