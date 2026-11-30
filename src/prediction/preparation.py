"""Data cleaning for the static (ML) dataset (Member 3).

Real triage records are messy, so the raw synthetic records deliberately
contain typical data-entry problems (see ``inject_quality_issues``). The
cleaning pipeline below fixes or removes them, BEFORE the train/test split
(so a duplicate can never sit in both splits). Every step is counted in a
``CleaningLog`` that goes into ``artifacts/data_report.md``.

Cleaning steps, in order:
1. symptoms: lowercase, trim, spaces/hyphens -> "_" (same as M1's
   ``normalize_symptom``), so "Chest Pain" becomes "chest_pain";
2. temperature recorded in Fahrenheit (86-113 "degrees") -> Celsius;
3. physiologically impossible values (outside M1's validation ranges,
   e.g. a disconnected sensor reporting SpO2 = 0) -> missing;
4. records missing a core vital (HR, systolic BP, SpO2, temperature) are
   dropped: M1 requires these four in every reading, so the model is never
   asked to predict without them; imputing them would invent data;
5. exact duplicates (same values, different record id: double entry) are
   dropped.

Respiratory rate stays optional: a missing value is kept and handled by the
feature step (imputation + ``respiratory_rate_missing`` flag).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Same ranges as M1's validation.py (environment README).
RANGES = {
    "age": (0, 120),
    "heart_rate": (20, 250),
    "systolic_blood_pressure": (40, 260),
    "oxygen_saturation": (50.0, 100.0),
    "temperature_celsius": (30.0, 45.0),
    "respiratory_rate": (4, 60),
}
CORE_VITALS = ("heart_rate", "systolic_blood_pressure", "oxygen_saturation", "temperature_celsius")
FAHRENHEIT_RANGE = (86.0, 113.0)  # 30-45 degC expressed in degF

CSV_COLUMNS = (
    "record_id", "age", "heart_rate", "systolic_blood_pressure", "oxygen_saturation",
    "temperature_celsius", "respiratory_rate", "symptoms", "risk_level",
)


@dataclass
class CleaningLog:
    raw_records: int = 0
    symptoms_normalised: int = 0
    fahrenheit_converted: int = 0
    out_of_range_set_missing: dict[str, int] = field(default_factory=dict)
    dropped_missing_core_vital: int = 0
    dropped_duplicates: int = 0
    clean_records: int = 0
    respiratory_rate_missing: int = 0

    def as_dict(self) -> dict:
        return dict(vars(self))


def normalise_symptom(text: str) -> str:
    return "_".join(text.strip().lower().replace("-", " ").split())


def inject_quality_issues(records: list[dict], rng: np.random.Generator) -> list[dict]:
    """Add realistic entry errors to clean records (labels are untouched)."""
    out: list[dict] = []
    next_id = len(records)
    for record in records:
        r = dict(record)
        u = rng.random(5)
        if u[0] < 0.05 and r["symptoms"]:  # free-text spelling
            r["symptoms"] = [s.replace("_", " ").title() for s in r["symptoms"]]
        if u[1] < 0.015:  # thermometer in Fahrenheit
            r["temperature_celsius"] = round(r["temperature_celsius"] * 9 / 5 + 32, 1)
        if u[2] < 0.01:  # disconnected sensor
            key = "oxygen_saturation" if rng.random() < 0.5 else "heart_rate"
            r[key] = 0
        if u[3] < 0.02:  # value not entered
            key = "temperature_celsius" if rng.random() < 0.5 else "heart_rate"
            r[key] = None
        out.append(r)
        if u[4] < 0.02:  # double entry under a new id
            dup = dict(r)
            dup["record_id"] = f"R{next_id:05d}"
            next_id += 1
            out.append(dup)
    return out


def clean_static_records(records: list[dict]) -> tuple[list[dict], CleaningLog]:
    log = CleaningLog(raw_records=len(records))
    log.out_of_range_set_missing = {k: 0 for k in RANGES}
    kept: list[dict] = []
    seen: set[tuple] = set()

    for record in records:
        r = dict(record)

        symptoms = [normalise_symptom(s) for s in r["symptoms"]]
        if symptoms != list(r["symptoms"]):
            log.symptoms_normalised += 1
        r["symptoms"] = sorted(set(symptoms))

        t = r["temperature_celsius"]
        if t is not None and FAHRENHEIT_RANGE[0] <= t <= FAHRENHEIT_RANGE[1]:
            r["temperature_celsius"] = round((t - 32) * 5 / 9, 1)
            log.fahrenheit_converted += 1

        for key, (low, high) in RANGES.items():
            value = r.get(key)
            if value is not None and not (low <= value <= high):
                r[key] = None
                log.out_of_range_set_missing[key] += 1

        if any(r[k] is None for k in CORE_VITALS):
            log.dropped_missing_core_vital += 1
            continue

        signature = tuple(
            tuple(r[k]) if isinstance(r[k], list) else r[k]
            for k in CSV_COLUMNS if k != "record_id"
        )
        if signature in seen:
            log.dropped_duplicates += 1
            continue
        seen.add(signature)
        kept.append(r)

    log.clean_records = len(kept)
    log.respiratory_rate_missing = sum(r["respiratory_rate"] is None for r in kept)
    return kept, log


def write_records_csv(records: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for r in records:
            writer.writerow(
                ["" if r[k] is None else (";".join(r[k]) if k == "symptoms" else r[k])
                 for k in CSV_COLUMNS]
            )
