"""Synthetic, reproducible datasets for the ML and DL risk models (Member 3).

No real patient data is used. The generators below are a SIMULATION designed
for the course: vitals are drawn from a hidden "severity" variable, and the
risk label comes from a points score INSPIRED by early-warning scores
(NEWS2-like bands) plus random noise. The noise means the label is not a
deterministic function of the features, so no model can reach 100 %.

Two datasets with two different questions:

1. Static dataset (ML): "how risky is the patient NOW?"
   Features = age, symptoms, newest reading. Label = score of the current
   state (vitals + age + symptoms) + noise.

2. Temporal dataset (DL): "where is the patient HEADING?"
   Features = a series of 1..8 readings taken 10-20 min apart.
   Label = vitals score PROJECTED 60 min after the last reading, following
   the patient's hidden trajectory (stable, deteriorating, improving or
   sudden deterioration) + noise. Two patients with the same last reading
   can therefore have different labels; only the trend tells them apart.
   This is the capability that justifies a recurrent network.

Not a clinical tool: thresholds are educational design decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import csv

import numpy as np

from .features import (
    CLASS_NAMES,
    KNOWN_SYMPTOMS,
    dl_sequence_from_arrays,
    ml_feature_vector,
)
from .preparation import CleaningLog, clean_static_records, inject_quality_issues

# Value ranges accepted by M1's validation (generated values are clipped to them).
HR_RANGE = (20, 250)
SBP_RANGE = (40, 260)
SPO2_RANGE = (50.0, 100.0)
TEMP_RANGE = (30.0, 45.0)
RR_RANGE = (4, 60)

PROJECTION_HORIZON_MIN = 60.0


# --------------------------------------------------------------- scoring
def vital_points(hr, sbp, spo2, temp, rr=None) -> np.ndarray:
    """Points per vital sign (NEWS2-like bands). Works on scalars or arrays.

    rr=None means "respiratory rate not part of the score".
    """
    hr, sbp, spo2, temp = (np.asarray(v, dtype=float) for v in (hr, sbp, spo2, temp))
    points = np.zeros(np.broadcast(hr, sbp, spo2, temp).shape)

    points += np.select(
        [hr <= 40, hr <= 50, hr <= 90, hr <= 110, hr <= 130], [3, 1, 0, 1, 2], 3
    )
    points += np.select(
        [sbp <= 90, sbp <= 100, sbp <= 110, sbp < 220], [3, 2, 1, 0], 3
    )
    points += np.select([spo2 <= 91, spo2 <= 93, spo2 <= 95], [3, 2, 1], 0)
    points += np.select(
        [temp <= 35.0, temp <= 36.0, temp <= 38.0, temp <= 39.0], [3, 1, 0, 1], 2
    )
    if rr is not None:
        rr = np.asarray(rr, dtype=float)
        points += np.select(
            [rr <= 8, rr <= 11, rr <= 20, rr <= 24], [3, 1, 0, 2], 3
        )
    return points


# Score -> class: [0, 3.5) low, [3.5, 5.5) medium, [5.5, 7.5) high, >= 7.5 critical
STATIC_CUTS = (3.5, 5.5, 7.5)
# The temporal score has no age/symptom/RR points, so its bands are lower.
TEMPORAL_CUTS = (2.5, 4.5, 6.5)


def score_to_class(score: np.ndarray, cuts: tuple[float, float, float]) -> np.ndarray:
    return np.digitize(score, cuts).astype(np.int64)  # 0=low ... 3=critical


# --------------------------------------------------------------- physiology
def _vitals_from_severity(severity, rng, offsets=None, noise=1.0):
    """Map a hidden severity in [0, 1] to vitals (higher = sicker)."""
    severity = np.asarray(severity, dtype=float)
    shape = severity.shape
    if offsets is None:
        offsets = {k: 0.0 for k in ("hr", "sbp", "spo2", "temp", "rr")}
    hr = 75 + 60 * severity + offsets["hr"] + rng.normal(0, 4 * noise, shape)
    sbp = 125 - 50 * severity + offsets["sbp"] + rng.normal(0, 5 * noise, shape)
    spo2 = 98 - 15 * severity + offsets["spo2"] + rng.normal(0, 1.0 * noise, shape)
    temp = 36.9 + 2.0 * severity + offsets["temp"] + rng.normal(0, 0.15 * noise, shape)
    rr = 15 + 14 * severity + offsets["rr"] + rng.normal(0, 1.5 * noise, shape)
    return (
        np.clip(np.round(hr), *HR_RANGE),
        np.clip(np.round(sbp), *SBP_RANGE),
        np.clip(np.round(spo2, 1), *SPO2_RANGE),
        np.clip(np.round(temp, 1), *TEMP_RANGE),
        np.clip(np.round(rr), *RR_RANGE),
    )


def _patient_offsets(rng) -> dict[str, float]:
    """Stable person-to-person differences (baseline heart rate, etc.)."""
    return {
        "hr": rng.normal(0, 8),
        "sbp": rng.normal(0, 10),
        "spo2": rng.normal(0, 1.0),
        "temp": rng.normal(0, 0.3),
        "rr": rng.normal(0, 2),
    }


def _symptoms(severity: float, temperature: float, rng) -> list[str]:
    found = []
    if rng.random() < 0.10 + 0.50 * severity:
        found.append("chest_pain")
    if rng.random() < 0.08 + 0.60 * severity:
        found.append("shortness_of_breath")
    if rng.random() < 0.20:
        found.append("abdominal_pain")
    if temperature >= 38.0 and rng.random() < 0.7:
        found.append("fever")
    elif 37.5 <= temperature < 38.0 and rng.random() < 0.4:
        found.append("moderate_fever")
    return found


# --------------------------------------------------------------- static (ML)
@dataclass
class StaticDataset:
    X: np.ndarray  # (n, len(ML_FEATURE_NAMES)), built from the CLEAN records
    y: np.ndarray  # (n,) class index
    raw_records: list[dict] = field(default_factory=list)    # with entry errors
    clean_records: list[dict] = field(default_factory=list)  # after preparation
    cleaning_log: CleaningLog | None = None


def record_features(record: dict) -> np.ndarray:
    return ml_feature_vector(
        record["age"], record["symptoms"], record["heart_rate"],
        record["systolic_blood_pressure"], record["oxygen_saturation"],
        record["temperature_celsius"], record["respiratory_rate"],
    )


def generate_static_dataset(n: int = 4000, seed: int = 42) -> StaticDataset:
    """Raw records (with entry errors) -> cleaning -> feature matrix."""
    clean_truth = _generate_static_records(n, seed)
    raw = inject_quality_issues(clean_truth, np.random.default_rng(seed + 1000))
    clean, log = clean_static_records(raw)
    X = np.vstack([record_features(r) for r in clean])
    y = np.array([CLASS_NAMES.index(r["risk_level"]) for r in clean], dtype=np.int64)
    return StaticDataset(X=X, y=y, raw_records=raw, clean_records=clean, cleaning_log=log)


def _generate_static_records(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    records, labels = [], []
    for _ in range(n):
        age = int(rng.integers(18, 96))
        severity = float(
            np.clip(rng.beta(1.2, 3.0) + 0.10 * (age - 55) / 40, 0.0, 1.0)
        )
        offsets = _patient_offsets(rng)
        hr, sbp, spo2, temp, rr = (
            float(v) for v in _vitals_from_severity(severity, rng, offsets, noise=2.0)
        )
        symptoms = _symptoms(severity, temp, rng)
        rr_measured = rng.random() > 0.4  # 40 % of rows have no respiratory rate

        # The label uses the TRUE respiratory rate even when it is not
        # given to the model: missing data really costs information.
        score = float(vital_points(hr, sbp, spo2, temp, rr))
        score += 1.0 if age >= 65 else 0.0
        score += 1.0 if "chest_pain" in symptoms else 0.0
        score += 1.0 if "shortness_of_breath" in symptoms else 0.0
        score += rng.normal(0, 0.75)

        records.append(
            {
                "record_id": f"R{len(records):05d}",
                "age": age,
                "heart_rate": int(hr),
                "systolic_blood_pressure": int(sbp),
                "oxygen_saturation": spo2,
                "temperature_celsius": temp,
                "respiratory_rate": int(rr) if rr_measured else None,
                "symptoms": symptoms,
            }
        )
        labels.append(score)
    classes = score_to_class(np.array(labels), STATIC_CUTS)
    for record, cls in zip(records, classes):
        record["risk_level"] = CLASS_NAMES[int(cls)]
    return records


# --------------------------------------------------------------- temporal (DL)
TRAJECTORIES = ("stable", "deteriorating", "improving", "sudden")
TRAJECTORY_PROBS = (0.35, 0.30, 0.20, 0.15)


@dataclass
class TemporalDataset:
    X: np.ndarray            # (n, SEQUENCE_LENGTH, n_features) normalised, left-padded
    mask: np.ndarray         # (n, SEQUENCE_LENGTH) 1 = real reading
    y: np.ndarray            # (n,) class index of the projected risk
    last_reading: np.ndarray  # (n, 4) raw newest vitals, for the "no history" baseline
    trajectory: np.ndarray   # (n,) trajectory name, for analysis only
    series: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # raw (vitals, minutes)


def generate_temporal_series(rng, n_readings: int, trajectory: str):
    """One synthetic patient series. Returns (vitals (n,4), minutes (n,), label)."""
    offsets = _patient_offsets(rng)
    s0 = float(rng.beta(1.2, 3.0))
    if trajectory == "stable":
        rate = rng.normal(0, 0.0005)
    elif trajectory == "deteriorating":
        rate = rng.uniform(0.0015, 0.005)  # severity per minute
    elif trajectory == "improving":
        rate = -rng.uniform(0.0015, 0.005)
        s0 = float(np.clip(s0 + 0.3, 0, 1))
    else:  # sudden: stable, then a jump and a worsening trend
        rate = 0.0

    gaps = rng.uniform(10, 20, n_readings)
    gaps[0] = 0.0
    minutes = np.cumsum(gaps)

    severity = np.clip(s0 + rate * minutes, 0.0, 1.0)
    if trajectory == "sudden" and n_readings >= 2:
        jump_at = int(rng.integers(1, n_readings))
        rate = rng.uniform(0.0015, 0.005)
        after = minutes[jump_at:] - minutes[jump_at]
        severity[jump_at:] = np.clip(
            severity[jump_at:] + rng.uniform(0.20, 0.35) + rate * after, 0, 1
        )
    elif trajectory == "sudden":
        rate = rng.uniform(0.0015, 0.005)

    hr, sbp, spo2, temp, _ = _vitals_from_severity(severity, rng, offsets, noise=1.0)
    vitals = np.column_stack([hr, sbp, spo2, temp])

    # Label: noiseless vitals 60 min after the last reading on the same trend.
    projected = float(np.clip(severity[-1] + rate * PROJECTION_HORIZON_MIN, 0, 1))
    p_hr, p_sbp, p_spo2, p_temp, _ = _vitals_from_severity(
        projected, rng, offsets, noise=0.0
    )
    score = float(vital_points(p_hr, p_sbp, p_spo2, p_temp)) + rng.normal(0, 0.6)
    label = int(score_to_class(np.array([score]), TEMPORAL_CUTS)[0])
    return vitals, minutes, label


def generate_temporal_dataset(n: int = 3000, seed: int = 7) -> TemporalDataset:
    rng = np.random.default_rng(seed)
    xs, masks, ys, lasts, kinds, series = [], [], [], [], [], []
    for _ in range(n):
        u = rng.random()
        # 10 % very short series (1-2 readings) so the model learns padding.
        n_readings = int(rng.integers(1, 3)) if u < 0.10 else int(rng.integers(3, 9))
        trajectory = str(rng.choice(TRAJECTORIES, p=TRAJECTORY_PROBS))
        vitals, minutes, label = generate_temporal_series(rng, n_readings, trajectory)
        x, mask = dl_sequence_from_arrays(vitals, minutes)
        xs.append(x)
        masks.append(mask)
        ys.append(label)
        lasts.append(vitals[-1])
        kinds.append(trajectory)
        series.append((vitals, minutes))
    return TemporalDataset(
        X=np.stack(xs),
        mask=np.stack(masks),
        y=np.array(ys, dtype=np.int64),
        last_reading=np.vstack(lasts),
        trajectory=np.array(kinds),
        series=series,
    )


def write_temporal_csv(data: TemporalDataset, path: str | Path) -> None:
    """Long format: one row per reading; label = projected risk of the series."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["series_id", "step", "minutes", "heart_rate", "systolic_blood_pressure",
             "oxygen_saturation", "temperature_celsius", "trajectory", "projected_risk_level"]
        )
        for i, (vitals, minutes) in enumerate(data.series):
            for step, (v, t) in enumerate(zip(vitals, minutes)):
                writer.writerow(
                    [f"S{i:05d}", step, round(float(t), 1), int(v[0]), int(v[1]),
                     float(v[2]), float(v[3]), data.trajectory[i], CLASS_NAMES[data.y[i]]]
                )


def class_distribution(y: np.ndarray) -> dict[str, int]:
    return {name: int((y == i).sum()) for i, name in enumerate(CLASS_NAMES)}


__all__ = [
    "KNOWN_SYMPTOMS",
    "StaticDataset",
    "TemporalDataset",
    "class_distribution",
    "generate_static_dataset",
    "generate_temporal_dataset",
    "generate_temporal_series",
    "score_to_class",
    "vital_points",
]
