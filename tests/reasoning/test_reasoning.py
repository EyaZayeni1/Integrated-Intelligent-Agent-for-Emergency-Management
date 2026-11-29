import json
from datetime import datetime, timedelta
from pathlib import Path

from mocks.mock_prediction import MockRiskPredictor
from reasoning.inference import backward_chain, forward_chain, stratify_rules
from reasoning.conversion import environment_facts
from reasoning.knowledge_base import KnowledgeBase
from reasoning.parser import (
    format_atom,
    parse_atom,
    parse_conclusion,
    parse_premise,
)
from reasoning.resolution import resolution_refutation
from reasoning.rules import build_rules
from reasoning.service import ReasoningService
from reasoning.unification import apply_subst, unify
from shared.results import ResultStatus
from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact, Rule
from shared.schemas.patient import PhysiologicalMeasurement, RiskLevel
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


def _positive_rules() -> list[Rule]:
    return [
        rule
        for rule in build_rules()
        if not any(premise.startswith("NOT ") for premise in rule.premises)
    ]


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


def test_negation_parser_and_conclusion_guard() -> None:
    assert parse_premise("NOT CriticalRisk(?x)") == (
        True,
        "CriticalRisk",
        ["?x"],
    )
    assert parse_premise("PatientWaiting(?x)") == (
        False,
        "PatientWaiting",
        ["?x"],
    )
    for malformed in ("NOT NOT CriticalRisk(?x)", "NOT", "not CriticalRisk(?x)"):
        try:
            parse_premise(malformed)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {malformed!r}")
    try:
        parse_conclusion("NOT CriticalRisk(?x)")
    except ValueError:
        pass
    else:
        raise AssertionError("A rule conclusion must not be negated.")


def test_stratification_rejects_negative_cycle_and_unsafe_variable() -> None:
    negative_cycle = [
        Rule(
            name="R1",
            premises=["PatientWaiting(?x)", "NOT CriticalRisk(?x)"],
            conclusion="RequiresICU(?x)",
        ),
        Rule(
            name="R2",
            premises=["RequiresICU(?x)"],
            conclusion="CriticalRisk(?x)",
        ),
    ]
    unsafe = [
        Rule(
            name="R1",
            premises=["PatientWaiting(?x)", "NOT CriticalRisk(?y)"],
            conclusion="RequiresEmergencyBed(?x)",
        )
    ]

    for rules in (negative_cycle, unsafe):
        try:
            stratify_rules(rules)
        except ValueError:
            continue
        raise AssertionError("Expected invalid rule set to be rejected.")


def test_service_returns_error_for_invalid_stratification_or_safety() -> None:
    snapshot = _initial_snapshot()
    invalid_rules = [
        Rule(
            name="R1",
            premises=["PatientWaiting(?x)", "NOT CriticalRisk(?x)"],
            conclusion="RequiresICU(?x)",
        ),
        Rule(
            name="R2",
            premises=["RequiresICU(?x)"],
            conclusion="CriticalRisk(?x)",
        ),
    ]

    result = ReasoningService(rules=invalid_rules).rebuild(snapshot, [])

    assert result.status == ResultStatus.INVALID
    assert result.errors
    assert "stratifiable" in result.errors[0].message


def test_invariant_rejects_icu_without_critical_risk() -> None:
    rules = [
        Rule(
            name="BROKEN-ICU",
            premises=["PatientWaiting(?x)"],
            conclusion="RequiresICU(?x)",
        )
    ]

    result = ReasoningService(rules=rules).rebuild(_initial_snapshot(), [])

    assert result.status == ResultStatus.ERROR
    assert result.errors
    assert "RequiresICU(p) implies CriticalRisk(p)" in result.errors[0].message


def test_invariant_rejects_critical_risk_without_accepted_prediction() -> None:
    rules = [
        Rule(
            name="BROKEN-CRITICAL",
            premises=["PatientWaiting(?x)"],
            conclusion="CriticalRisk(?x)",
        ),
        Rule(
            name="ICU",
            premises=["CriticalRisk(?x)"],
            conclusion="RequiresICU(?x)",
        ),
    ]

    result = ReasoningService(rules=rules).rebuild(_initial_snapshot(), [])

    assert result.status == ResultStatus.ERROR
    assert result.errors
    assert "accepted critical-level prediction" in result.errors[0].message


def test_invariant_rejects_conflicting_icu_and_emergency_bed_requirements() -> None:
    rules = [
        Rule(
            name="CRITICAL",
            premises=["DL_Risk(?x, critical)"],
            conclusion="CriticalRisk(?x)",
        ),
        Rule(
            name="ICU",
            premises=["CriticalRisk(?x)"],
            conclusion="RequiresICU(?x)",
        ),
        Rule(
            name="BROKEN-EMERGENCY",
            premises=["PatientWaiting(?x)"],
            conclusion="RequiresEmergencyBed(?x)",
        ),
    ]
    prediction = _prediction(
        "P1",
        PredictionSource.DL,
        RiskLevel.CRITICAL,
        0.91,
        datetime(2026, 1, 1),
    )

    result = ReasoningService(rules=rules).rebuild(
        _initial_snapshot(),
        [prediction],
    )

    assert result.status == ResultStatus.ERROR
    assert result.errors
    assert "cannot require both ICU and emergency bed" in result.errors[0].message


def test_invariant_helpers_detect_duplicate_and_untraced_conclusions() -> None:
    fact = Fact(predicate="HighRisk", arguments=["P1"])
    kb = KnowledgeBase()
    kb.add_fact(fact, source="derived")

    duplicate_error = ReasoningService._invariant_error(
        kb,
        [fact, fact],
        [],
    )
    untraced_error = ReasoningService._invariant_error(
        kb,
        [fact],
        [],
    )

    assert duplicate_error is not None
    assert "duplicate facts" in duplicate_error
    assert untraced_error is not None
    assert "apply_rule trace step" in untraced_error


def test_stratified_negation_fires_for_absent_lower_stratum_fact() -> None:
    snapshot = _initial_snapshot(include_other_patients=True)
    service = ReasoningService()
    result = service.rebuild(snapshot, [])

    assert result.status == ResultStatus.OK, result.errors
    assert result.data is not None
    assert _has_fact(result.data.conclusions, "RequiresEmergencyBed", "P2")
    assert _has_fact(result.data.conclusions, "RequiresGeneralDoctor", "P2")
    assert any(
        step.operation == "negation_as_failure"
        and step.details == "NOT CriticalRisk(P2) holds: no proof"
        for step in result.data.trace
    )

    resolved, trace = resolution_refutation(
        service._knowledge_base,
        service.rules,
        "RequiresEmergencyBed(P2)",
    )
    assert resolved is True
    assert any(step.operation == "negation_as_failure" for step in trace)


def test_forward_chaining_reaches_fixpoint_without_duplicate_facts() -> None:
    kb = KnowledgeBase()
    kb.add_fact(Fact(predicate="DL_Risk", arguments=["P1", "critical"]), "dl")

    rules = _positive_rules()
    trace = forward_chain(kb, rules)

    assert kb.has_fact(Fact(predicate="CriticalRisk", arguments=["P1"]))
    assert kb.has_fact(Fact(predicate="RequiresICU", arguments=["P1"]))
    assert kb.has_fact(Fact(predicate="RequiresUrgentEvaluation", arguments=["P1"]))
    fact_keys = {
        (fact.predicate, tuple(fact.arguments))
        for fact in kb.to_fact_list()
    }
    assert len(kb.to_fact_list()) == len(fact_keys)
    assert any(step.operation == "apply_rule" for step in trace)
    assert backward_chain(kb, rules, "RequiresICU(P1)")
    assert not backward_chain(kb, rules, "RequiresICU(P2)")


def test_resolution_proves_and_refutes_goals() -> None:
    kb = KnowledgeBase()
    kb.add_fact(Fact(predicate="CriticalRisk", arguments=["P1"]))

    rules = _positive_rules()
    proved, proof_trace = resolution_refutation(
        kb,
        rules,
        "RequiresICU(P1)",
    )
    disproved, non_proof_trace = resolution_refutation(
        kb,
        rules,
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

    assert result.status == ResultStatus.OK, result.errors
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


def test_vitals_conversion_uses_schema_fields_and_units() -> None:
    snapshot = _initial_snapshot()
    patient = snapshot.patients[0].model_copy(
        update={
            "physiological_history": [
                PhysiologicalMeasurement(
                    timestamp=datetime(2026, 1, 1),
                    heart_rate=100,
                    systolic_blood_pressure=89,
                    oxygen_saturation=88.0,
                    temperature_celsius=39.0,
                )
            ]
        }
    )
    snapshot = snapshot.model_copy(update={"patients": [patient]})

    facts = environment_facts(snapshot)

    assert _has_fact(facts, "LowBloodPressure", "P1")
    assert _has_fact(facts, "OxygenSaturation", "P1", "88.0")
    assert _has_fact(facts, "Temperature", "P1", "39.0")


def test_unknown_prediction_is_warned_and_ignored() -> None:
    prediction = _prediction(
        "UNKNOWN",
        PredictionSource.ML,
        RiskLevel.HIGH,
        0.9,
        datetime(2026, 1, 1),
    )
    service = ReasoningService()

    result = service.rebuild(_initial_snapshot(), [prediction])

    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert service._knowledge_base is not None
    assert not service._knowledge_base.facts_by_predicate("ML_Risk")
    assert any(
        step.operation == "warning"
        and "prediction for unknown patient_id" in step.details
        for step in result.data.trace
    )
    assert any(
        step.operation == "prediction_ignored"
        and "probability 0.9" in step.details
        for step in result.data.trace
    )


def test_conflicting_predictions_are_kept_separate_and_traced() -> None:
    generated_at = datetime(2026, 1, 1)
    predictions = [
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.LOW,
            0.7,
            generated_at,
        ),
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.CRITICAL,
            0.91,
            generated_at,
        ),
    ]
    service = ReasoningService()

    result = service.rebuild(_initial_snapshot(), predictions)

    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert service._knowledge_base is not None
    assert service._knowledge_base.has_fact(
        Fact(predicate="ML_Risk", arguments=["P1", "low"])
    )
    assert service._knowledge_base.has_fact(
        Fact(predicate="DL_Risk", arguments=["P1", "critical"])
    )
    assert any(
        step.operation == "conflict"
        and step.details
        == "ML=low, DL=critical: higher level takes precedence"
        for step in result.data.trace
    )


def test_missing_vitals_warn_without_creating_vital_facts() -> None:
    service = ReasoningService()

    result = service.rebuild(_initial_snapshot(), [])

    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert service._knowledge_base is not None
    assert not service._knowledge_base.facts_by_predicate("LowBloodPressure")
    assert not service._knowledge_base.facts_by_predicate("OxygenSaturation")
    assert not service._knowledge_base.facts_by_predicate("Temperature")
    assert any(
        step.operation == "warning" and "no physiological_history" in step.details
        for step in result.data.trace
    )


def test_unbound_or_non_numeric_builtin_emits_warning_not_exception() -> None:
    rules = [
        Rule(
            name="R1",
            premises=["LessThan(?value, 90)"],
            conclusion="HighRisk(P1)",
        )
    ]

    result = ReasoningService(rules=rules).rebuild(_initial_snapshot(), [])

    assert result.status == ResultStatus.OK
    assert result.data is not None
    assert not _has_fact(result.data.conclusions, "HighRisk", "P1")
    assert any(
        step.operation == "warning" and "unbound numeric argument" in step.details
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
        step.operation == "prediction_accepted"
        and "DL_Risk(P1, medium)" in step.details
        and "probability 0.9" in step.details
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


def _assert_forward_resolution_equivalence(
    snapshot: EnvironmentState,
    predictions: list[RiskPrediction],
) -> None:
    service = ReasoningService()
    result = service.rebuild(snapshot, predictions)

    assert result.status == ResultStatus.OK, result.errors
    assert result.data is not None
    assert service._knowledge_base is not None

    patients = [
        fact.arguments[0]
        for fact in service._knowledge_base.facts_by_predicate("Patient")
    ]
    candidates: set[tuple[str, tuple[str, ...]]] = set()
    for rule in service.rules:
        predicate, arguments = parse_conclusion(rule.conclusion)
        for patient_id in patients:
            grounded_arguments = [
                patient_id if argument.startswith("?") else argument
                for argument in arguments
            ]
            candidates.add((predicate, tuple(grounded_arguments)))

    resolved = set()
    for predicate, arguments in sorted(candidates):
        atom = format_atom(predicate, list(arguments))
        proved, _ = resolution_refutation(
            service._knowledge_base,
            service.rules,
            atom,
        )
        if proved:
            resolved.add((predicate, arguments))

    forward = {
        (fact.predicate, tuple(fact.arguments))
        for fact in result.data.conclusions
    }
    assert resolved == forward


def test_forward_and_resolution_agree_for_simulation_scenarios() -> None:
    snapshot = _initial_snapshot(include_other_patients=True)
    predictions = [
        prediction
        for patient in snapshot.patients
        for prediction in MockRiskPredictor().predict_all(patient)
    ]
    _assert_forward_resolution_equivalence(snapshot, predictions)
    _assert_forward_resolution_equivalence(snapshot, [])


def test_shuffled_snapshot_and_prediction_order_is_deterministic() -> None:
    snapshot = _initial_snapshot(include_other_patients=True)
    predictions = [
        prediction
        for patient in snapshot.patients
        for prediction in MockRiskPredictor().predict_all(patient)
    ]
    shuffled_snapshot = snapshot.model_copy(
        update={
            "patients": [
                patient.model_copy(
                    update={
                        "symptoms": list(reversed(patient.symptoms)),
                        "physiological_history": list(
                            reversed(patient.physiological_history)
                        ),
                    }
                )
                for patient in reversed(snapshot.patients)
            ],
            "staff": list(reversed(snapshot.staff)),
            "resources": list(reversed(snapshot.resources)),
        }
    )
    service = ReasoningService()
    original = service.rebuild(snapshot, predictions)
    shuffled = service.rebuild(
        shuffled_snapshot,
        list(reversed(predictions)),
    )

    assert original.status == ResultStatus.OK, original.errors
    assert shuffled.status == ResultStatus.OK, shuffled.errors
    assert original.data is not None and shuffled.data is not None
    assert original.data.conclusions == shuffled.data.conclusions
    assert original.data.trace == shuffled.data.trace


def test_patient_recovery_removes_only_unsupported_requirements() -> None:
    start = datetime(2026, 1, 1)
    snapshot = _initial_snapshot()
    initial_predictions = [
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.HIGH,
            0.87,
            start,
        ),
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.CRITICAL,
            0.91,
            start,
        ),
    ]
    initial_service = ReasoningService()
    initial = initial_service.rebuild(snapshot, initial_predictions)
    assert initial.status == ResultStatus.OK, initial.errors
    assert initial.data is not None
    assert _has_fact(initial.data.conclusions, "RequiresICU", "P1")
    assert _has_fact(
        initial.data.conclusions,
        "RequiresSpecialist",
        "P1",
        "cardiology",
    )
    _assert_forward_resolution_equivalence(snapshot, initial_predictions)

    partial_predictions = [
        initial_predictions[0],
        _prediction(
            "P1",
            PredictionSource.DL,
            RiskLevel.MEDIUM,
            0.4,
            start + timedelta(seconds=1),
        ),
    ]
    partial = ReasoningService().rebuild(snapshot, partial_predictions)
    assert partial.status == ResultStatus.OK, partial.errors
    assert partial.data is not None
    assert not _has_fact(partial.data.conclusions, "RequiresICU", "P1")
    assert _has_fact(partial.data.conclusions, "HighRisk", "P1")
    assert _has_fact(
        partial.data.conclusions,
        "RequiresSpecialist",
        "P1",
        "cardiology",
    )

    recovered_patient = snapshot.patients[0].model_copy(
        update={
            "physiological_history": [
                PhysiologicalMeasurement(
                    timestamp=start + timedelta(seconds=2),
                    heart_rate=80,
                    systolic_blood_pressure=120,
                    oxygen_saturation=98.0,
                    temperature_celsius=37.0,
                )
            ]
        }
    )
    recovered_snapshot = snapshot.model_copy(
        update={"patients": [recovered_patient]}
    )
    full_predictions = [
        _prediction(
            "P1",
            PredictionSource.ML,
            RiskLevel.LOW,
            0.7,
            start + timedelta(seconds=2),
        ),
        partial_predictions[1],
    ]
    full = ReasoningService().rebuild(recovered_snapshot, full_predictions)
    assert full.status == ResultStatus.OK, full.errors
    assert full.data is not None
    assert not _has_fact(full.data.conclusions, "CriticalRisk", "P1")
    assert not _has_fact(full.data.conclusions, "RequiresICU", "P1")
    assert not _has_fact(full.data.conclusions, "HighRisk", "P1")
    assert not _has_fact(
        full.data.conclusions,
        "RequiresSpecialist",
        "P1",
        "cardiology",
    )
    assert _has_fact(full.data.conclusions, "RequiresEmergencyBed", "P1")
    _assert_forward_resolution_equivalence(
        recovered_snapshot,
        full_predictions,
    )
