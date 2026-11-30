from typing import Protocol

from ..schemas.patient import Patient
from ..schemas.prediction import RiskPrediction


class RiskPredictionPort(Protocol):
    def predict_ml(self, patient: Patient) -> RiskPrediction: ...
    def predict_dl(self, patient: Patient) -> RiskPrediction: ...
    def predict_all(self, patient: Patient) -> list[RiskPrediction]: ...
