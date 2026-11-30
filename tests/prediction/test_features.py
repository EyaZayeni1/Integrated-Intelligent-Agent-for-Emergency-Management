from datetime import datetime, timedelta

import numpy as np
import pytest

from prediction.features import (
    DEFAULT_RESPIRATORY_RATE,
    ML_FEATURE_NAMES,
    SEQUENCE_LENGTH,
    InsufficientDataError,
    dl_sequence,
    ml_features,
)
from shared.schemas.patient import Patient, PhysiologicalMeasurement

T0 = datetime(2026, 1, 1, 8, 0)


def _reading(minute: int, hr: int = 80, rr: int | None = None) -> PhysiologicalMeasurement:
    return PhysiologicalMeasurement(
        timestamp=T0 + timedelta(minutes=minute),
        heart_rate=hr,
        systolic_blood_pressure=120,
        oxygen_saturation=97.0,
        temperature_celsius=37.0,
        respiratory_rate=rr,
    )


def _patient(readings, symptoms=("chest_pain",)) -> Patient:
    return Patient(id="P1", age=72, symptoms=list(symptoms), physiological_history=readings)


def test_ml_features_use_the_newest_reading_even_if_unordered() -> None:
    patient = _patient([_reading(30, hr=130), _reading(0, hr=90)])
    row = dict(zip(ML_FEATURE_NAMES, ml_features(patient)))
    assert row["heart_rate"] == 130
    assert row["age"] == 72
    assert row["symptom_chest_pain"] == 1.0
    assert row["symptom_fever"] == 0.0


def test_missing_respiratory_rate_is_imputed_and_flagged() -> None:
    missing = dict(zip(ML_FEATURE_NAMES, ml_features(_patient([_reading(0)]))))
    given = dict(zip(ML_FEATURE_NAMES, ml_features(_patient([_reading(0, rr=24)]))))
    assert missing["respiratory_rate"] == DEFAULT_RESPIRATORY_RATE
    assert missing["respiratory_rate_missing"] == 1.0
    assert given["respiratory_rate"] == 24 and given["respiratory_rate_missing"] == 0.0


def test_unknown_symptom_counts_but_has_no_one_hot_column() -> None:
    row = dict(zip(ML_FEATURE_NAMES, ml_features(_patient([_reading(0)], ["headache"]))))
    assert row["symptom_count"] == 1.0
    assert sum(v for k, v in row.items() if k.startswith("symptom_") and k != "symptom_count") == 0


def test_no_reading_raises_insufficient_data() -> None:
    with pytest.raises(InsufficientDataError):
        ml_features(_patient([]))
    with pytest.raises(InsufficientDataError):
        dl_sequence(_patient([]))


def test_short_series_is_left_padded_with_mask() -> None:
    x, mask = dl_sequence(_patient([_reading(0, hr=142)]))  # P4 case: one reading
    assert x.shape == (SEQUENCE_LENGTH, 5)
    assert mask.tolist() == [0.0] * (SEQUENCE_LENGTH - 1) + [1.0]
    assert np.all(x[:-1] == 0.0)
    assert x[-1, 0] == pytest.approx((142 - 80) / 25)


def test_long_series_keeps_the_newest_readings_and_time_gaps() -> None:
    readings = [_reading(15 * i, hr=60 + i) for i in range(12)]
    readings.append(_reading(15 * 11 + 30, hr=99))  # 30 min gap at the end
    x, mask = dl_sequence(_patient(readings))
    assert mask.sum() == SEQUENCE_LENGTH
    assert x[-1, 0] == pytest.approx((99 - 80) / 25)
    assert x[-1, 4] == pytest.approx((30 - 15) / 15)  # minutes_since_previous normalised
