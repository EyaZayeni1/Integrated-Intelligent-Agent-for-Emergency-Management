from enum import Enum
from typing import Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field

from .errors import ModuleError


T = TypeVar("T")


class ResultStatus(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    ERROR = "error"
    INVALID = "invalid"


class ModuleResult(BaseModel, Generic[T]):
    status: ResultStatus
    schema_version: str = "1.0"
    data: T | None = None
    errors: list[ModuleError] = Field(default_factory=list)
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
