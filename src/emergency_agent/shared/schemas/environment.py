from datetime import datetime

from pydantic import BaseModel, Field

from .patient import Patient
from .resource import HospitalResource
from .staff import MedicalStaff


class EnvironmentState(BaseModel):
    state_id: str
    revision: int
    timestamp: datetime
    patients: list[Patient]
    staff: list[MedicalStaff]
    resources: list[HospitalResource]
    objectives: list[str] = Field(default_factory=list)
    constraints: dict[str, object] = Field(default_factory=dict)
