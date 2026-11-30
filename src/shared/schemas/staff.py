from enum import Enum

from pydantic import BaseModel, Field


class StaffSpecialty(str, Enum):
    GENERAL = "general"
    CARDIOLOGY = "cardiology"
    EMERGENCY = "emergency"
    ICU = "icu"


class MedicalStaff(BaseModel):
    id: str
    name: str
    role: str
    specialty: StaffSpecialty
    available: bool = True
    assigned_patient_ids: list[str] = Field(default_factory=list)

