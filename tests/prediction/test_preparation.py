import csv
import json

import numpy as np

from prediction.dataset import generate_static_dataset
from prediction.preparation import RANGES, clean_static_records, inject_quality_issues
from prediction.train import DATA_DIR, DATA_REPORT_FILE, DEFAULT_ARTIFACTS_DIR


def _record(**overrides) -> dict:
    base = {
        "record_id": "R00000", "age": 60, "heart_rate": 90, "systolic_blood_pressure": 120,
        "oxygen_saturation": 96.0, "temperature_celsius": 37.0, "respiratory_rate": None,
        "symptoms": ["chest_pain"], "risk_level": "low",
    }
    base.update(overrides)
    return base


def test_each_cleaning_rule() -> None:
    raw = [
        _record(record_id="R1", symptoms=["Chest Pain", " shortness-of-breath "]),
        _record(record_id="R2", temperature_celsius=101.3),       # Fahrenheit
        _record(record_id="R3", oxygen_saturation=0),             # sensor error -> dropped
        _record(record_id="R4", heart_rate=None),                 # missing core vital -> dropped
        _record(record_id="R5", age=33),
        _record(record_id="R6", age=33),                          # double entry -> dropped
        _record(record_id="R7", respiratory_rate=None, age=34),   # optional, kept
    ]
    clean, log = clean_static_records(raw)
    assert [r["record_id"] for r in clean] == ["R1", "R2", "R5", "R7"]
    assert clean[0]["symptoms"] == ["chest_pain", "shortness_of_breath"]
    assert clean[1]["temperature_celsius"] == 38.5
    assert log.fahrenheit_converted == 1
    assert log.out_of_range_set_missing["oxygen_saturation"] == 1
    assert log.dropped_missing_core_vital == 2
    assert log.dropped_duplicates == 1


def test_generated_raw_data_is_dirty_and_clean_data_is_valid() -> None:
    data = generate_static_dataset(1000, seed=1)
    log = data.cleaning_log
    assert log.raw_records > 1000  # duplicates were injected
    assert log.fahrenheit_converted > 0 and log.dropped_duplicates > 0
    assert log.clean_records == len(data.y) == len(data.X)
    for record in data.clean_records:
        for key, (low, high) in RANGES.items():
            if record[key] is not None:
                assert low <= record[key] <= high
    assert not np.isnan(data.X).any()


def test_injection_never_changes_labels() -> None:
    clean = [_record(record_id=f"R{i}", age=20 + i, risk_level="high") for i in range(200)]
    dirty = inject_quality_issues(clean, np.random.default_rng(0))
    assert {r["risk_level"] for r in dirty} == {"high"}


def test_shipped_data_deliverables() -> None:
    data_dir = DEFAULT_ARTIFACTS_DIR / DATA_DIR
    for name in ("static_raw.csv", "static_clean.csv", "temporal_series.csv"):
        with (data_dir / name).open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
    report = (DEFAULT_ARTIFACTS_DIR / DATA_REPORT_FILE).read_text(encoding="utf-8")
    assert "Cleaning" in report and "Preprocessing" in report

    examples = json.loads((DEFAULT_ARTIFACTS_DIR / "example_predictions.json").read_text(encoding="utf-8"))
    by_id = {p["patient_id"]: p for ex in examples["examples"] for p in ex["patients"]}
    assert by_id["P9"]["predictions"] == []
    assert by_id["P1"]["kb_facts"][1].startswith("DL_Risk(P1,critical")
