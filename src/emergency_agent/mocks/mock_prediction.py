from datetime import datetime

from ..shared.schemas.patient import Patient, RiskLevel
from ..shared.schemas.prediction import PredictionSource, RiskPrediction


class MockRiskPredictor:
    def predict_ml(self, patient: Patient) -> RiskPrediction:
        level = RiskLevel.HIGH if patient.id == "P1" else RiskLevel.MEDIUM
        probability = 0.87 if level == RiskLevel.HIGH else 0.72
        return RiskPrediction(
            patient_id=patient.id,
            source=PredictionSource.ML,
            risk_level=level,
            probability=probability,
            model_name="mock_random_forest",
            model_version="1.0",
            generated_at=datetime.now(),
        )

    def predict_dl(self, patient: Patient) -> RiskPrediction:
        level = RiskLevel.CRITICAL if patient.id == "P1" else RiskLevel.MEDIUM
        probability = 0.91 if level == RiskLevel.CRITICAL else 0.68
        return RiskPrediction(
            patient_id=patient.id,
            source=PredictionSource.DL,
            risk_level=level,
            probability=probability,
            model_name="mock_gru",
            model_version="1.0",
            generated_at=datetime.now(),
        )

    def predict_all(self, patient: Patient) -> list[RiskPrediction]:
        return [self.predict_ml(patient), self.predict_dl(patient)]
