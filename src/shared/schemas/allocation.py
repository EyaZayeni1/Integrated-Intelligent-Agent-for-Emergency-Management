from enum import Enum

from pydantic import BaseModel


class SearchStrategy(str, Enum):
    UCS = "ucs"
    A_STAR = "a_star"


class ResourceAssignment(BaseModel):
    patient_id: str
    resource_id: str | None = None
    staff_id: str | None = None
    requirement: str


class ResourceAllocation(BaseModel):
    allocation_id: str
    state_revision: int
    assignments: list[ResourceAssignment]
    estimated_cost: float
    strategy_used: SearchStrategy
    valid: bool = True


class SearchStatistics(BaseModel):
    explored_states: int
    generated_states: int
    execution_time_ms: float
    solution_cost: float
    queue_peak_size: int


class AllocationResult(BaseModel):
    allocation: ResourceAllocation | None
    statistics: SearchStatistics
    trace: list[str]
