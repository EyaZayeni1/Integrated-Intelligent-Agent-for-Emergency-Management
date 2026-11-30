from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PatientStatus(str, Enum):
    WAITING = "waiting"
    UNDER_TREATMENT = "under_treatment"
    TRANSFERRED = "transferred"
    DISCHARGED = "discharged"


class PhysiologicalMeasurement(BaseModel):
    timestamp: datetime
    heart_rate: int
    systolic_blood_pressure: int
    oxygen_saturation: float
    temperature_celsius: float
    respiratory_rate: int | None = None


class Patient(BaseModel):
    id: str
    age: int
    sex: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    physiological_history: list[PhysiologicalMeasurement] = Field(default_factory=list)
    status: PatientStatus = PatientStatus.WAITING
    assigned_staff_ids: list[str] = Field(default_factory=list)
    assigned_resource_ids: list[str] = Field(default_factory=list)

