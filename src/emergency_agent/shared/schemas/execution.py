from enum import Enum

from pydantic import BaseModel, Field

from ..errors import ModuleError


class ExecutionStatus(str, Enum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INVALIDATED = "invalidated"


class ExecutionResult(BaseModel):
    plan_id: str
    action_id: str | None = None
    status: ExecutionStatus
    state_revision: int
    effects_applied: list[str] = Field(default_factory=list)
    errors: list[ModuleError] = Field(default_factory=list)
