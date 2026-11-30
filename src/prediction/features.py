"""Feature engineering shared by training and inference (Member 3).

The same functions are used to build the training matrices and to convert a
live ``Patient`` into model inputs, so training and inference never drift
apart.

* ML (structured data): one vector per patient = age, the NEWEST reading,
  and the symptoms.
* DL (temporal data): the sequence of readings (oldest first), padded on the
  left to ``SEQUENCE_LENGTH`` steps, with a mask that marks real readings.

Educational simulation only: these features do not support real diagnosis.
"""

from __future__ import annotations

import numpy as np

from shared.schemas.patient import Patient, PhysiologicalMeasurement, RiskLevel


class InsufficientDataError(ValueError):
    """Raised when a patient has no physiological reading to predict from."""


# Class index <-> RiskLevel. The order matters: index 0 is the lowest risk.
RISK_LEVELS: tuple[RiskLevel, ...] = (
    RiskLevel.LOW,
    RiskLevel.MEDIUM,
    RiskLevel.HIGH,
    RiskLevel.CRITICAL,
)
CLASS_NAMES: tuple[str, ...] = tuple(level.value for level in RISK_LEVELS)

# Same spellings as M1's validation vocabulary and M2's rules.
KNOWN_SYMPTOMS: tuple[str, ...] = (
    "chest_pain",
    "shortness_of_breath",
    "abdominal_pain",
    "fever",
    "moderate_fever",
)

# ---------------------------------------------------------------- ML features
ML_FEATURE_NAMES: tuple[str, ...] = (
    "age",
    "heart_rate",
    "systolic_blood_pressure",
    "oxygen_saturation",
    "temperature_celsius",
    "respiratory_rate",
    "respiratory_rate_missing",
    *(f"symptom_{name}" for name in KNOWN_SYMPTOMS),
    "symptom_count",
)

# Respiratory rate is optional in M1's schema (null in the scenarios).
# A missing value is replaced by a normal adult value AND flagged by
# ``respiratory_rate_missing`` so the model knows it was not measured.
DEFAULT_RESPIRATORY_RATE = 16.0


def sorted_history(patient: Patient) -> list[PhysiologicalMeasurement]:
    """Readings oldest first (M1 already sends them in order; we make sure)."""
    return sorted(patient.physiological_history, key=lambda m: m.timestamp)


def ml_feature_vector(
    age: float,
    symptoms: list[str] | tuple[str, ...],
    heart_rate: float,
    systolic_blood_pressure: float,
    oxygen_saturation: float,
    temperature_celsius: float,
    respiratory_rate: float | None,
) -> np.ndarray:
    """Build one ML row. Used by the dataset generator and by inference."""
    symptom_set = set(symptoms)
    rr_missing = respiratory_rate is None
    row = [
        float(age),
        float(heart_rate),
        float(systolic_blood_pressure),
        float(oxygen_saturation),
        float(temperature_celsius),
        DEFAULT_RESPIRATORY_RATE if rr_missing else float(respiratory_rate),
        1.0 if rr_missing else 0.0,
        *(1.0 if name in symptom_set else 0.0 for name in KNOWN_SYMPTOMS),
        float(len(symptom_set)),
    ]
    return np.asarray(row, dtype=np.float64)


def ml_features(patient: Patient) -> np.ndarray:
    """Features of the patient's CURRENT state (newest reading only)."""
    history = sorted_history(patient)
    if not history:
        raise InsufficientDataError(
            f"patient {patient.id!r} has no physiological reading"
        )
    latest = history[-1]
    return ml_feature_vector(
        age=patient.age,
        symptoms=patient.symptoms,
        heart_rate=latest.heart_rate,
        systolic_blood_pressure=latest.systolic_blood_pressure,
        oxygen_saturation=latest.oxygen_saturation,
        temperature_celsius=latest.temperature_celsius,
        respiratory_rate=latest.respiratory_rate,
    )


# ---------------------------------------------------------------- DL features
SEQUENCE_LENGTH = 8  # the GRU sees at most the 8 newest readings (2 hours at 15 min)

DL_FEATURE_NAMES: tuple[str, ...] = (
    "heart_rate",
    "systolic_blood_pressure",
    "oxygen_saturation",
    "temperature_celsius",
    "minutes_since_previous",
)

# Fixed (not fitted) normalisation: value -> (value - center) / scale.
# Fixed constants keep inference identical whatever data was used to train.
DL_CENTER = np.array([80.0, 120.0, 95.0, 37.0, 15.0])
DL_SCALE = np.array([25.0, 25.0, 5.0, 1.0, 15.0])


def dl_sequence_from_arrays(
    vitals: np.ndarray, minutes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalise, truncate and left-pad one sequence.

    vitals:  shape (n, 4) = heart rate, systolic BP, SpO2, temperature
    minutes: shape (n,)   = time of each reading in minutes (increasing)

    Returns X of shape (SEQUENCE_LENGTH, 5) and mask of shape (SEQUENCE_LENGTH,).
    Padding is on the LEFT so the newest reading is always the last step,
    which is the step whose hidden state the classifier reads.
    """
    vitals = np.asarray(vitals, dtype=np.float64)
    minutes = np.asarray(minutes, dtype=np.float64)
    n = len(vitals)
    if n == 0:
        raise InsufficientDataError("empty physiological series")

    gaps = np.zeros(n)
    gaps[1:] = np.diff(minutes)  # first reading has no previous one -> 0
    raw = np.column_stack([vitals, gaps])[-SEQUENCE_LENGTH:]
    kept = len(raw)

    x = np.zeros((SEQUENCE_LENGTH, len(DL_FEATURE_NAMES)))
    mask = np.zeros(SEQUENCE_LENGTH)
    x[SEQUENCE_LENGTH - kept :] = (raw - DL_CENTER) / DL_SCALE
    mask[SEQUENCE_LENGTH - kept :] = 1.0
    return x, mask


def dl_sequence(patient: Patient) -> tuple[np.ndarray, np.ndarray]:
    """Temporal input of one patient (see ``dl_sequence_from_arrays``)."""
    history = sorted_history(patient)
    if not history:
        raise InsufficientDataError(
            f"patient {patient.id!r} has no physiological reading"
        )
    start = history[0].timestamp
    vitals = np.array(
        [
            [
                m.heart_rate,
                m.systolic_blood_pressure,
                m.oxygen_saturation,
                m.temperature_celsius,
            ]
            for m in history
        ],
        dtype=np.float64,
    )
    minutes = np.array(
        [(m.timestamp - start).total_seconds() / 60.0 for m in history]
    )
    return dl_sequence_from_arrays(vitals, minutes)
