from enum import Enum

from pydantic import BaseModel


class ErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    MODEL_NOT_READY = "MODEL_NOT_READY"
    NO_FEASIBLE_ALLOCATION = "NO_FEASIBLE_ALLOCATION"
    PLAN_NOT_GENERATED = "PLAN_NOT_GENERATED"
    STALE_STATE = "STALE_STATE"
    CONFLICT = "CONFLICT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ModuleError(BaseModel):
    code: ErrorCode
    message: str
    field: str | None = None
