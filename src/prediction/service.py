"""RiskPredictor: Member 3's implementation of ``RiskPredictionPort``.

Drop-in replacement for ``mocks.MockRiskPredictor``:

    predict_ml(patient)  -> RiskPrediction  (source=ml, structured current state)
    predict_dl(patient)  -> RiskPrediction  (source=dl, temporal evolution)
    predict_all(patient) -> list[RiskPrediction]

Guarantees for the other members:
* patient_id is always ``patient.id`` (never invented).
* risk_level is a shared ``RiskLevel`` (lowercase: low/medium/high/critical).
* probability is a Python float in [0, 1]: the model's probability of the
  predicted level.
* generated_at is the wall-clock time of the prediction and is strictly
  increasing across calls of one predictor, so M2's "newest prediction per
  (patient, source)" rule always picks the latest one.
* No reading -> no prediction: predict_ml / predict_dl raise
  ``InsufficientDataError``; predict_all skips that prediction and never
  raises. Missing data therefore never creates an ML_Risk / DL_Risk fact.

This module does not store environment state, derive facts, allocate
resources or plan.
"""

from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import sklearn

from shared.schemas.patient import Patient
from shared.schemas.prediction import PredictionSource, RiskPrediction

from .features import RISK_LEVELS, InsufficientDataError, dl_sequence, ml_features
from .gru import GRUClassifier
from .train import (
    DEFAULT_ARTIFACTS_DIR,
    DL_FILE,
    DL_MODEL_NAME,
    METADATA_FILE,
    ML_FILE,
    MODEL_VERSION,
    TrainingConfig,
    fit_ml,
    train_all,
)

logger = logging.getLogger(__name__)


class RiskPredictor:
    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else DEFAULT_ARTIFACTS_DIR
        self._clock = clock or datetime.now
        self._last_generated_at: datetime | None = None
        self._loaded = False
        self.warnings: list[str] = []  # human-readable notes (skipped predictions, fallbacks)

    # ------------------------------------------------------------ contract
    def predict_ml(self, patient: Patient) -> RiskPrediction:
        self._ensure_loaded()
        features = ml_features(patient)  # raises InsufficientDataError
        proba = self._ml_model.predict_proba(features[None, :])[0]
        # A classifier's columns follow its classes_; map them back to 0..3.
        full = np.zeros(len(RISK_LEVELS))
        full[np.asarray(self._ml_model.classes_, dtype=int)] = proba
        return self._prediction(patient, PredictionSource.ML, full, self._ml_name)

    def predict_dl(self, patient: Patient) -> RiskPrediction:
        self._ensure_loaded()
        x, mask = dl_sequence(patient)  # raises InsufficientDataError
        proba = self._dl_model.predict_proba(x, mask)[0]
        return self._prediction(patient, PredictionSource.DL, proba, DL_MODEL_NAME)

    def predict_all(self, patient: Patient) -> list[RiskPrediction]:
        results: list[RiskPrediction] = []
        for source, predict in (("ml", self.predict_ml), ("dl", self.predict_dl)):
            try:
                results.append(predict(patient))
            except InsufficientDataError as exc:
                self._warn(f"{source} prediction skipped for {patient.id}: {exc}")
            except Exception as exc:  # never break the agent's decision cycle
                self._warn(f"{source} prediction failed for {patient.id}: {exc!r}")
        return results

    # ------------------------------------------------------------ helpers
    @property
    def model_info(self) -> dict:
        self._ensure_loaded()
        return {
            "model_version": self._version,
            "ml_model": self._ml_name,
            "dl_model": DL_MODEL_NAME,
            "artifacts_dir": str(self.artifacts_dir),
        }

    def _prediction(
        self, patient: Patient, source: PredictionSource, proba: np.ndarray, model_name: str
    ) -> RiskPrediction:
        index = int(np.argmax(proba))
        probability = float(min(1.0, max(0.0, float(proba[index]))))
        return RiskPrediction(
            patient_id=patient.id,
            source=source,
            risk_level=RISK_LEVELS[index],
            probability=round(probability, 4),
            model_name=model_name,
            model_version=self._version,
            generated_at=self._next_timestamp(),
        )

    def _next_timestamp(self) -> datetime:
        now = self._clock()
        if self._last_generated_at is not None and now <= self._last_generated_at:
            now = self._last_generated_at + timedelta(microseconds=1)
        self._last_generated_at = now
        return now

    def _warn(self, message: str) -> None:
        self.warnings.append(message)
        logger.warning(message)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        metadata_path = self.artifacts_dir / METADATA_FILE
        if not metadata_path.exists():
            self._warn(f"no trained models in {self.artifacts_dir}; training them now")
            train_all(self.artifacts_dir)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self._version = str(metadata.get("model_version", MODEL_VERSION))
        self._ml_name = metadata["ml"]["name"]
        self._dl_model = GRUClassifier.load(self.artifacts_dir / DL_FILE)
        self._ml_model = self._load_ml(metadata)
        self._loaded = True

    def _load_ml(self, metadata: dict):
        """Load the pickled ML model, or refit it identically from the seed.

        The pickle (``ml_model.joblib``, ~7 MB) is not committed to git and
        pickles are not guaranteed across scikit-learn versions. Training is
        seeded and takes about a second, so refitting gives the same model.
        """
        saved_version = metadata.get("library_versions", {}).get("scikit-learn")
        path = self.artifacts_dir / ML_FILE
        if path.exists() and saved_version == sklearn.__version__:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return joblib.load(path)
            except Exception as exc:  # corrupted file, etc.
                self._warn(f"could not load {path.name} ({exc!r}); refitting")
        elif path.exists():
            self._warn(
                f"scikit-learn {sklearn.__version__} differs from training "
                f"version {saved_version}; refitting {self._ml_name} from the seed"
            )
        else:
            logger.info("fitting %s from the training seed (no pickle)", self._ml_name)
        config = TrainingConfig(**metadata.get("config", {}))
        return _refit_ml(self._ml_name, config)


_REFIT_CACHE: dict[tuple, object] = {}


def _refit_ml(name: str, config: TrainingConfig):
    """Seeded refit, cached per process (fitted models are only read)."""
    key = (name, tuple(sorted(vars(config).items())))
    if key not in _REFIT_CACHE:
        _REFIT_CACHE[key] = fit_ml(name, config)
    return _REFIT_CACHE[key]
