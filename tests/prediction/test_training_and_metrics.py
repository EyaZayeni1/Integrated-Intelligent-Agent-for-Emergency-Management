import json

from prediction.train import (
    DEFAULT_ARTIFACTS_DIR,
    DL_FILE,
    METADATA_FILE,
    ML_FILE,
    REPORT_FILE,
    TrainingConfig,
    train_all,
)


def test_training_pipeline_writes_all_artifacts(tmp_path) -> None:
    config = TrainingConfig(n_static=400, n_temporal=400, gru_epochs=3)
    meta = train_all(tmp_path, config)
    for name in (ML_FILE, DL_FILE, METADATA_FILE, REPORT_FILE, "data_report.md",
                 "data/static_raw.csv", "data/static_clean.csv", "data/temporal_series.csv"):
        assert (tmp_path / name).exists()
    assert meta["ml"]["name"] in meta["ml"]["cross_validation"]
    assert set(meta["ml"]["test_metrics"]) >= {"accuracy", "f1_macro", "confusion_matrix"}


def test_shipped_models_reach_expected_quality() -> None:
    meta = json.loads((DEFAULT_ARTIFACTS_DIR / METADATA_FILE).read_text(encoding="utf-8"))
    ml, dl = meta["ml"]["test_metrics"], meta["dl"]["test_metrics"]
    assert ml["f1_macro"] > 0.6 and ml["critical_recall"] > 0.75
    assert dl["f1_macro"] > 0.6 and dl["critical_recall"] > 0.7
    # The temporal model must add something over a model without history.
    assert dl["f1_macro"] > meta["dl"]["baseline_last_reading_rf"]["f1_macro"] + 0.05
