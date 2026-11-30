"""Evaluation metrics for the risk models (Member 3)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .features import CLASS_NAMES

_LABELS = list(range(len(CLASS_NAMES)))


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, macro precision/recall/F1, per-class scores, confusion matrix.

    Macro averages give every class the same weight, so the rarer
    "critical" class counts as much as "low". Critical recall is reported
    separately: missing a critical patient is the most costly error here.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=_LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1_score(y_true, y_pred, labels=_LABELS, average="macro", zero_division=0)),
        "critical_recall": float(recall[-1]),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=_LABELS).tolist(),
    }


def format_per_class(per_class: dict) -> str:
    rows = ["| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for name, v in per_class.items():
        rows.append(
            f"| {name} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
        )
    return "\n".join(rows)


def format_confusion_matrix(matrix: list[list[int]]) -> str:
    """Markdown table; rows = true class, columns = predicted class."""
    header = "| true \\ predicted | " + " | ".join(CLASS_NAMES) + " |"
    sep = "|---" * (len(CLASS_NAMES) + 1) + "|"
    rows = [
        f"| {CLASS_NAMES[i]} | " + " | ".join(str(v) for v in row) + " |"
        for i, row in enumerate(matrix)
    ]
    return "\n".join([header, sep, *rows])
