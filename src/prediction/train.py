"""Train, evaluate and save the ML and DL risk models (Member 3).

Usage (from the repository root, after ``pip install -e ".[test]"``):

    python -m prediction.train                # writes src/prediction/artifacts/
    python -m prediction.train --out some/dir # somewhere else

Everything is seeded, so running it twice gives the same models and metrics.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .dataset import (
    TEMPORAL_CUTS,
    STATIC_CUTS,
    class_distribution,
    generate_static_dataset,
    generate_temporal_dataset,
    write_temporal_csv,
)
from .evaluation import evaluate, format_confusion_matrix, format_per_class
from .exploration import render_data_report
from .preparation import write_records_csv
from .features import CLASS_NAMES, DL_FEATURE_NAMES, ML_FEATURE_NAMES, SEQUENCE_LENGTH
from .gru import GRUClassifier
from .ml_model import build_model, cross_validate_candidates, select_best

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_VERSION = "1.0.0"
DL_MODEL_NAME = "gru_vitals"

ML_FILE = "ml_model.joblib"
DL_FILE = "gru_model.npz"
METADATA_FILE = "metadata.json"
REPORT_FILE = "evaluation_report.md"
DATA_REPORT_FILE = "data_report.md"
DATA_DIR = "data"


@dataclass
class TrainingConfig:
    seed: int = 42
    n_static: int = 4000
    n_temporal: int = 4000
    test_size: float = 0.2
    gru_hidden: int = 16
    gru_epochs: int = 60
    gru_learning_rate: float = 0.01
    gru_batch_size: int = 64


# ------------------------------------------------------------------- ML
def static_split(config: TrainingConfig):
    data = generate_static_dataset(config.n_static, config.seed)
    return train_test_split(
        data.X, data.y, test_size=config.test_size, stratify=data.y, random_state=config.seed
    )


def fit_ml(name: str, config: TrainingConfig):
    """Refit one named ML model exactly as during training (used as fallback)."""
    X_train, _, y_train, _ = static_split(config)
    model = build_model(name, config.seed)
    model.fit(X_train, y_train)
    return model


def train_ml(config: TrainingConfig):
    X_train, X_test, y_train, y_test = static_split(config)
    cv = cross_validate_candidates(X_train, y_train, config.seed)
    best = select_best(cv)

    test_scores = {}
    models = {}
    for name in cv:  # every candidate is scored once on the test set for the report
        model = build_model(name, config.seed)
        model.fit(X_train, y_train)
        models[name] = model
        test_scores[name] = evaluate(y_test, model.predict(X_test))

    info = {
        "name": best,
        "selection": "highest 5-fold cross-validated macro F1 on the training split",
        "cross_validation": cv,
        "test_metrics_all_candidates": {
            k: {m: v[m] for m in ("accuracy", "f1_macro", "critical_recall")}
            for k, v in test_scores.items()
        },
        "test_metrics": test_scores[best],
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "class_distribution": class_distribution(np.concatenate([y_train, y_test])),
        "features": list(ML_FEATURE_NAMES),
        "label_cuts": list(STATIC_CUTS),
    }
    if best == "random_forest":
        importances = models[best].feature_importances_
        info["feature_importances"] = {
            f: round(float(v), 4)
            for f, v in sorted(zip(ML_FEATURE_NAMES, importances), key=lambda t: -t[1])
        }
    return models[best], info


# ------------------------------------------------------------------- DL
def train_dl(config: TrainingConfig):
    data = generate_temporal_dataset(config.n_temporal, config.seed + 1)
    idx = np.arange(len(data.y))
    idx_train, idx_rest = train_test_split(
        idx, test_size=0.30, stratify=data.y, random_state=config.seed
    )
    idx_val, idx_test = train_test_split(
        idx_rest, test_size=0.50, stratify=data.y[idx_rest], random_state=config.seed
    )

    counts = np.bincount(data.y[idx_train], minlength=len(CLASS_NAMES))
    class_weights = len(idx_train) / (len(CLASS_NAMES) * np.maximum(counts, 1))

    gru = GRUClassifier(
        input_size=len(DL_FEATURE_NAMES),
        hidden_size=config.gru_hidden,
        n_classes=len(CLASS_NAMES),
        seed=config.seed,
    )
    history = gru.fit(
        data.X[idx_train], data.mask[idx_train], data.y[idx_train],
        data.X[idx_val], data.mask[idx_val], data.y[idx_val],
        epochs=config.gru_epochs,
        batch_size=config.gru_batch_size,
        learning_rate=config.gru_learning_rate,
        class_weights=class_weights,
        seed=config.seed,
    )

    y_test = data.y[idx_test]
    gru_pred = gru.predict(data.X[idx_test], data.mask[idx_test])

    # Baseline: a random forest that only sees the NEWEST reading (no history).
    # The gap between the two shows what the temporal model adds.
    baseline = RandomForestClassifier(
        n_estimators=150, max_depth=10, min_samples_leaf=3,
        class_weight="balanced", random_state=config.seed, n_jobs=1,
    )
    baseline.fit(data.last_reading[idx_train], data.y[idx_train])
    base_pred = baseline.predict(data.last_reading[idx_test])

    by_trajectory = {}
    for kind in np.unique(data.trajectory[idx_test]):
        sel = data.trajectory[idx_test] == kind
        by_trajectory[str(kind)] = {
            "n": int(sel.sum()),
            "gru_accuracy": float((gru_pred[sel] == y_test[sel]).mean()),
            "last_reading_rf_accuracy": float((base_pred[sel] == y_test[sel]).mean()),
        }

    info = {
        "name": DL_MODEL_NAME,
        "architecture": f"GRU(hidden={config.gru_hidden}) -> dense softmax({len(CLASS_NAMES)}), NumPy",
        "sequence_length": SEQUENCE_LENGTH,
        "features": list(DL_FEATURE_NAMES),
        "label": "risk projected 60 min after the last reading",
        "label_cuts": list(TEMPORAL_CUTS),
        "epochs_run": len(history),
        "best_val_loss": float(min(h["val_loss"] for h in history)),
        "history": history,
        "test_metrics": evaluate(y_test, gru_pred),
        "baseline_last_reading_rf": evaluate(y_test, base_pred),
        "accuracy_by_trajectory": by_trajectory,
        "n_train": int(len(idx_train)),
        "n_val": int(len(idx_val)),
        "n_test": int(len(idx_test)),
        "class_distribution": class_distribution(data.y),
    }
    return gru, info


# ------------------------------------------------------------------- all
def train_all(
    output_dir: str | Path = DEFAULT_ARTIFACTS_DIR, config: TrainingConfig | None = None
) -> dict:
    config = config or TrainingConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepared data + exploration report (same seeds as the training below).
    static = generate_static_dataset(config.n_static, config.seed)
    temporal = generate_temporal_dataset(config.n_temporal, config.seed + 1)
    data_dir = output_dir / DATA_DIR
    write_records_csv(static.raw_records, data_dir / "static_raw.csv")
    write_records_csv(static.clean_records, data_dir / "static_clean.csv")
    write_temporal_csv(temporal, data_dir / "temporal_series.csv")
    (output_dir / DATA_REPORT_FILE).write_text(
        render_data_report(static, temporal), encoding="utf-8"
    )

    # 2. Models
    ml_model, ml_info = train_ml(config)
    gru, dl_info = train_dl(config)

    joblib.dump(ml_model, output_dir / ML_FILE)
    gru.save(output_dir / DL_FILE)

    metadata = {
        "model_version": MODEL_VERSION,
        "library_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "config": asdict(config),
        "cleaning": static.cleaning_log.as_dict(),
        "ml": ml_info,
        "dl": dl_info,
        "disclaimer": "Synthetic educational data; not a medical device.",
    }
    (output_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / REPORT_FILE).write_text(render_report(metadata), encoding="utf-8")
    return metadata


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def render_report(meta: dict) -> str:
    ml, dl = meta["ml"], meta["dl"]
    lines = [
        "# M3 - Evaluation report (generated by `python -m prediction.train`)",
        "",
        f"Model version {meta['model_version']}, seed {meta['config']['seed']}. "
        "Synthetic educational data only: these numbers measure how well the models "
        "recover the simulation's labelling rule, not clinical performance.",
        "",
        "## ML - risk from the current structured state",
        "",
        f"Train/test: {ml['n_train']}/{ml['n_test']} (stratified). "
        f"Class distribution: {ml['class_distribution']}.",
        "",
        "| model | CV macro F1 (5-fold, train) | test accuracy | test macro F1 | test critical recall |",
        "|---|---|---|---|---|",
    ]
    for name, cv in ml["cross_validation"].items():
        t = ml["test_metrics_all_candidates"][name]
        mark = " **(selected)**" if name == ml["name"] else ""
        lines.append(
            f"| {name}{mark} | {_fmt(cv['cv_f1_macro_mean'])} ± {_fmt(cv['cv_f1_macro_std'])} "
            f"| {_fmt(t['accuracy'])} | {_fmt(t['f1_macro'])} | {_fmt(t['critical_recall'])} |"
        )
    lines += [
        "",
        f"Selection rule: {ml['selection']}. The test set is used once, for reporting.",
        "",
        f"Selected model ({ml['name']}) on the test set: accuracy {_fmt(ml['test_metrics']['accuracy'])}, "
        f"macro precision {_fmt(ml['test_metrics']['precision_macro'])}, "
        f"macro recall {_fmt(ml['test_metrics']['recall_macro'])}, "
        f"macro F1 {_fmt(ml['test_metrics']['f1_macro'])}.",
        "",
        format_per_class(ml["test_metrics"]["per_class"]),
        "",
        "Confusion matrix (rows = true class, columns = predicted):",
        "",
        format_confusion_matrix(ml["test_metrics"]["confusion_matrix"]),
        "",
    ]
    if "feature_importances" in ml:
        top = list(ml["feature_importances"].items())[:6]
        lines += ["Top feature importances: " + ", ".join(f"{k} {v}" for k, v in top) + ".", ""]

    t, b = dl["test_metrics"], dl["baseline_last_reading_rf"]
    lines += [
        "## DL - risk from the temporal evolution of vitals",
        "",
        f"{dl['architecture']}, input = last {dl['sequence_length']} readings "
        f"({', '.join(dl['features'])}), label = {dl['label']}. "
        f"Train/val/test: {dl['n_train']}/{dl['n_val']}/{dl['n_test']}; "
        f"early stopping after {dl['epochs_run']} epochs.",
        "",
        "| model (same temporal test set) | accuracy | macro precision | macro recall | macro F1 | critical recall |",
        "|---|---|---|---|---|---|",
        f"| GRU on the series | {_fmt(t['accuracy'])} | {_fmt(t['precision_macro'])} | {_fmt(t['recall_macro'])} "
        f"| {_fmt(t['f1_macro'])} | {_fmt(t['critical_recall'])} |",
        f"| Random forest on the newest reading only | {_fmt(b['accuracy'])} | {_fmt(b['precision_macro'])} "
        f"| {_fmt(b['recall_macro'])} | {_fmt(b['f1_macro'])} | {_fmt(b['critical_recall'])} |",
        "",
        "GRU per class:",
        "",
        format_per_class(t["per_class"]),
        "",
        "Accuracy by hidden trajectory type:",
        "",
        "| trajectory | n | GRU | newest-reading RF |",
        "|---|---|---|---|",
    ]
    for kind, v in dl["accuracy_by_trajectory"].items():
        lines.append(
            f"| {kind} | {v['n']} | {_fmt(v['gru_accuracy'])} | {_fmt(v['last_reading_rf_accuracy'])} |"
        )
    lines += [
        "",
        "GRU confusion matrix:",
        "",
        format_confusion_matrix(t["confusion_matrix"]),
        "",
        "## Limitations",
        "",
        "- Synthetic data: labels follow an early-warning-style points score chosen by the team, "
        "so the models learn that rule plus noise. Real data would be noisier, biased and incomplete.",
        "- Label noise is deliberate; it bounds the achievable accuracy (neighbouring classes are confused, "
        "low and critical almost never are).",
        "- Class imbalance (see the class distributions above) is handled with class weights; "
        "critical recall is reported separately because a missed critical patient is the costliest error.",
        "- Overfitting control: cross-validation for ML; validation split, L2 and early stopping for the GRU.",
        "- Respiratory rate is missing in the scenarios; the ML model imputes it and gets a missing flag. "
        "The GRU does not use it.",
        "- A series with 1 reading has no trend: the GRU then relies on the current values only.",
        "- Probabilities are the softmax/forest scores of the predicted class; they are not calibrated "
        "clinical probabilities. M2 only uses them as thresholds (0.8 for high/critical).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the M3 ML and DL risk models.")
    parser.add_argument("--out", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    args = parser.parse_args(argv)
    meta = train_all(args.out, TrainingConfig(seed=args.seed))
    print(f"ML selected: {meta['ml']['name']}  test macro F1 = {meta['ml']['test_metrics']['f1_macro']:.3f}")
    print(f"DL {meta['dl']['name']}: test macro F1 = {meta['dl']['test_metrics']['f1_macro']:.3f} "
          f"(newest-reading baseline {meta['dl']['baseline_last_reading_rf']['f1_macro']:.3f})")
    print(f"Artifacts written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
