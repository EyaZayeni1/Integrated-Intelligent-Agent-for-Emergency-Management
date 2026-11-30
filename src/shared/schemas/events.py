from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class EnvironmentEventType(str, Enum):
    PATIENT_ADDED = "patient_added"
    PATIENT_UPDATED = "patient_updated"
    PATIENT_STATUS_CHANGED = "patient_status_changed"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    RESOURCE_AVAILABLE = "resource_available"
    STAFF_UNAVAILABLE = "staff_unavailable"
    STAFF_AVAILABLE = "staff_available"
    RESOURCE_ASSIGNED = "resource_assigned"
    RESOURCE_RELEASED = "resource_released"


class EnvironmentEvent(BaseModel):
    event_id: str
    type: EnvironmentEventType
    timestamp: datetime
    entity_id: str
    payload: dict[str, object] = Field(default_factory=dict)
    source: str = "interface"
