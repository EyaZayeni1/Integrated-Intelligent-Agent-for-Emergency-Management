from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from .patient import RiskLevel


class PredictionSource(str, Enum):
    ML = "ml"
    DL = "dl"


class RiskPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    patient_id: str
    source: PredictionSource
    risk_level: RiskLevel
    probability: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str
    generated_at: datetime
