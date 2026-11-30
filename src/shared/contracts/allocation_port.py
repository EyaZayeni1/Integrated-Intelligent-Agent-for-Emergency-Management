from typing import Protocol

from ..results import ModuleResult
from ..schemas.allocation import AllocationResult
from ..schemas.environment import EnvironmentState
from ..schemas.inference import LogicalInferenceResult


class ResourceAllocationPort(Protocol):
    def allocate(
        self,
        snapshot: EnvironmentState,
        inference: LogicalInferenceResult,
        strategy: str = "a_star",
    ) -> ModuleResult[AllocationResult]: ...
