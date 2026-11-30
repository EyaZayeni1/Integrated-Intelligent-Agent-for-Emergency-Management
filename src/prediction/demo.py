"""Demonstration of Member 3's risk prediction and its integration with M1/M2.

    python -m prediction.demo

1. Predictions on M1's hospital scenario (P1-P3), shown as KB-style facts.
2. Why a temporal model: same newest reading, three different trends.
3. Integration: predictions -> M2's ReasoningService -> CriticalRisk / RequiresICU.
4. Dynamic scenario: P4 arrives, ICU1 fails, P1 worsens -> new predictions.

Educational simulation only: not a medical device.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from shared.schemas.patient import Patient, PhysiologicalMeasurement

from .service import RiskPredictor


def _fact(prediction) -> str:
    return (
        f"{prediction.source.value.upper()}_Risk({prediction.patient_id},"
        f"{prediction.risk_level.value},{prediction.probability:.2f})"
    )


def _trend_patient(series: list[tuple[int, int, float, float]]) -> Patient:
    start = datetime(2026, 1, 1, 8, 0)
    return Patient(
        id="PX",
        age=50,
        physiological_history=[
            PhysiologicalMeasurement(
                timestamp=start + timedelta(minutes=15 * i),
                heart_rate=hr,
                systolic_blood_pressure=bp,
                oxygen_saturation=spo2,
                temperature_celsius=temp,
            )
            for i, (hr, bp, spo2, temp) in enumerate(series)
        ],
    )


TREND_EXAMPLES = {
    "deteriorating": [(84, 120, 97.0, 37.1), (92, 114, 96.0, 37.3), (100, 108, 95.0, 37.5),
                      (106, 104, 94.0, 37.6), (112, 100, 93.0, 37.8)],
    "stable": [(112, 100, 93.0, 37.8)] * 5,
    "improving": [(130, 82, 88.0, 38.6), (126, 88, 89.0, 38.4), (120, 93, 91.0, 38.2),
                  (116, 97, 92.0, 38.0), (112, 100, 93.0, 37.8)],
}


def _conclusions(reasoning, env, predictions) -> list[str]:
    result = reasoning.rebuild(env.get_snapshot(), predictions)
    if result.data is None:
        return [f"reasoning error: {[e.message for e in result.errors]}"]
    wanted = {"CriticalRisk", "RequiresICU", "RequiresEmergencyBed", "RequiresUrgentEvaluation"}
    return sorted(
        f"{c.predicate}({','.join(c.arguments)})"
        for c in result.data.conclusions
        if c.predicate in wanted
    )


def export_examples(path) -> dict:
    """Write structured prediction examples (scenario + dynamic P4) as JSON."""
    import json
    from pathlib import Path

    from environment.io import load_environment, load_events

    predictor = RiskPredictor(clock=lambda: datetime(2026, 1, 1, 9, 0))  # reproducible stamps
    env = load_environment()

    def block(title, patients):
        items = []
        for patient in patients:
            preds = predictor.predict_all(patient)
            items.append({
                "patient_id": patient.id,
                "readings": len(patient.physiological_history),
                "predictions": [p.model_dump(mode="json") for p in preds],
                "kb_facts": [_fact(p) for p in preds],
            })
        return {"situation": title, "patients": items}

    examples = {
        "description": "RiskPrediction objects produced by prediction.RiskPredictor "
                       "(generated_at uses a fixed demo clock). Educational simulation only.",
        "examples": [block("hospital_scenario.json at 09:00", env.list_patients("waiting"))],
    }
    env.apply_event(load_events()[0])
    examples["examples"].append(
        block("after EVT-1-P4-ARRIVES (single reading)", [env.get_patient("P4")])
    )
    examples["examples"].append(
        block("no physiological reading -> no prediction",
              [Patient(id="P9", age=40, symptoms=["fever"])])
    )
    examples["examples"].append(
        block("same newest reading, different trends",
              [_trend_patient(s).model_copy(update={"id": f"PX_{name}"})
               for name, s in TREND_EXAMPLES.items()])
    )
    Path(path).write_text(json.dumps(examples, indent=2), encoding="utf-8")
    return examples


def main(argv: list[str] | None = None) -> int:
    import argparse

    from environment.io import load_environment, load_events

    parser = argparse.ArgumentParser(description="M3 prediction demo")
    parser.add_argument("--export", metavar="JSON", help="also write structured examples to this file")
    args = parser.parse_args(argv)
    if args.export:
        export_examples(args.export)
        print(f"Structured examples written to {args.export}\n")

    predictor = RiskPredictor()
    info = predictor.model_info
    print(f"Models: ML={info['ml_model']}  DL={info['dl_model']}  version {info['model_version']}\n")

    env = load_environment()
    print("1) Predictions on the hospital scenario")
    predictions = []
    for patient in env.list_patients("waiting"):
        for prediction in predictor.predict_all(patient):
            predictions.append(prediction)
            print("   ", _fact(prediction))

    print("\n2) Same newest reading (HR 112, SBP 100, SpO2 93, 37.8 C), different history")
    for name, series in TREND_EXAMPLES.items():
        patient = _trend_patient(series)
        ml, dl = predictor.predict_ml(patient), predictor.predict_dl(patient)
        print(f"    {name:<13} ML: {ml.risk_level.value:<8} {ml.probability:.2f}"
              f"   DL: {dl.risk_level.value:<8} {dl.probability:.2f}")
    print("    -> ML sees only the current state; the GRU also sees where it is heading.")

    try:
        from reasoning.service import ReasoningService
    except ImportError:  # M2 not available: stop after the M3-only part
        return 0

    reasoning = ReasoningService()
    print("\n3) Predictions inserted into M2's knowledge base")
    for line in _conclusions(reasoning, env, predictions):
        print("   ", line)

    print("\n4) Dynamic scenario")
    for event in load_events():
        env.apply_event(event)
        predictions = [
            p for patient in env.list_patients("waiting") for p in predictor.predict_all(patient)
        ]
        print(f"  after {event.event_id}:")
        for prediction in predictions:
            if prediction.patient_id in {"P1", "P4"}:
                print("     ", _fact(prediction))
        print("      =>", ", ".join(c for c in _conclusions(reasoning, env, predictions) if "ICU" in c or "Critical" in c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
