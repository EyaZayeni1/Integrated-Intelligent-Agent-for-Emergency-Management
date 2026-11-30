"""Contract tests: RiskPredictor must be a drop-in for MockRiskPredictor."""

from datetime import datetime, timedelta

import pytest

from environment.io import load_environment, load_events
from prediction import InsufficientDataError, RiskPredictor
from prediction.demo import TREND_EXAMPLES, _trend_patient
from shared.contracts.prediction_port import RiskPredictionPort
from shared.schemas.patient import Patient, RiskLevel
from shared.schemas.prediction import PredictionSource, RiskPrediction

LEVEL_ORDER = ["low", "medium", "high", "critical"]


@pytest.fixture(scope="module")
def predictor() -> RiskPredictor:
    return RiskPredictor()


@pytest.fixture
def env():
    return load_environment()


def test_implements_the_port(predictor) -> None:
    port: RiskPredictionPort = predictor  # static shape check for readers
    for name in ("predict_ml", "predict_dl", "predict_all"):
        assert callable(getattr(port, name))


def test_output_format_matches_the_contract(predictor, env) -> None:
    for patient in env.list_patients():
        predictions = predictor.predict_all(patient)
        assert [p.source for p in predictions] == [PredictionSource.ML, PredictionSource.DL]
        for p in predictions:
            assert isinstance(p, RiskPrediction)
            assert p.patient_id == patient.id
            assert isinstance(p.probability, float) and 0.0 <= p.probability <= 1.0
            assert p.risk_level.value in LEVEL_ORDER  # lowercase shared enum
            assert p.model_name and p.model_version


def test_generated_at_strictly_increases_even_with_a_frozen_clock(env) -> None:
    frozen = datetime(2026, 1, 1, 9, 0)
    predictor = RiskPredictor(clock=lambda: frozen)
    stamps = [p.generated_at for pt in env.list_patients() for p in predictor.predict_all(pt)]
    assert all(a < b for a, b in zip(stamps, stamps[1:]))


def test_scenario_risk_levels(predictor, env) -> None:
    by_patient = {p.id: predictor.predict_all(p) for p in env.list_patients()}
    ml, dl = by_patient["P1"]
    assert dl.risk_level == RiskLevel.CRITICAL and dl.probability >= 0.8
    assert ml.risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL}
    for stable in ("P2", "P3"):
        for p in by_patient[stable]:
            assert p.risk_level in {RiskLevel.LOW, RiskLevel.MEDIUM}


def test_dynamic_events_new_patient_with_a_single_reading(predictor, env) -> None:
    for event in load_events():
        env.apply_event(event)
    p4 = env.get_patient("P4")
    assert len(p4.physiological_history) == 1
    ml, dl = predictor.predict_all(p4)
    assert dl.risk_level == RiskLevel.CRITICAL and dl.probability >= 0.8
    assert ml.risk_level == RiskLevel.CRITICAL
    # P1 worsened at 09:30: still critical, new reading taken into account.
    assert predictor.predict_dl(env.get_patient("P1")).risk_level == RiskLevel.CRITICAL


def test_no_reading_gives_no_prediction(predictor) -> None:
    patient = Patient(id="P9", age=40, symptoms=["fever"])
    with pytest.raises(InsufficientDataError):
        predictor.predict_ml(patient)
    with pytest.raises(InsufficientDataError):
        predictor.predict_dl(patient)
    assert predictor.predict_all(patient) == []  # never raises
    assert any("P9" in w for w in predictor.warnings)


def test_dl_uses_the_trend_and_ml_does_not(predictor) -> None:
    ml = {k: predictor.predict_ml(_trend_patient(v)) for k, v in TREND_EXAMPLES.items()}
    dl = {k: predictor.predict_dl(_trend_patient(v)) for k, v in TREND_EXAMPLES.items()}
    # Same newest reading -> identical ML output.
    assert len({(p.risk_level, p.probability) for p in ml.values()}) == 1
    rank = {k: LEVEL_ORDER.index(p.risk_level.value) for k, p in dl.items()}
    assert rank["deteriorating"] > rank["stable"] > rank["improving"]


def test_predictions_are_deterministic(env) -> None:
    first = [(p.risk_level, p.probability) for pt in env.list_patients() for p in RiskPredictor().predict_all(pt)]
    second = [(p.risk_level, p.probability) for pt in env.list_patients() for p in RiskPredictor().predict_all(pt)]
    assert first == second


def test_unexpected_model_error_is_caught_by_predict_all(env) -> None:
    predictor = RiskPredictor()

    def broken(_patient):
        raise RuntimeError("boom")

    predictor.predict_ml = broken
    predictions = predictor.predict_all(env.get_patient("P1"))
    assert [p.source for p in predictions] == [PredictionSource.DL]
    assert any("boom" in w for w in predictor.warnings)


def test_sklearn_version_mismatch_refits_the_same_model(tmp_path, env) -> None:
    import json
    import shutil

    from prediction.train import DEFAULT_ARTIFACTS_DIR, METADATA_FILE, ML_FILE

    shutil.copytree(DEFAULT_ARTIFACTS_DIR, tmp_path / "art")
    (tmp_path / "art" / ML_FILE).write_bytes(b"pickle from another version")
    meta_path = tmp_path / "art" / METADATA_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["library_versions"]["scikit-learn"] = "0.0.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    refitted = RiskPredictor(tmp_path / "art")
    original = RiskPredictor()
    patient = env.get_patient("P1")
    assert refitted.predict_ml(patient).probability == pytest.approx(original.predict_ml(patient).probability)
    assert any("refitting" in w for w in refitted.warnings)
