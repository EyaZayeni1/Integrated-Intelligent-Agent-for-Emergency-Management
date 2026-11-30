from enum import Enum

from pydantic import BaseModel, Field


class ResourceType(str, Enum):
    EMERGENCY_BED = "emergency_bed"
    ICU_BED = "icu_bed"
    EXAMINATION_ROOM = "examination_room"
    VENTILATOR = "ventilator"


class HospitalResource(BaseModel):
    id: str
    type: ResourceType
    available: bool = True
    compatible_patient_ids: list[str] = Field(default_factory=list)

