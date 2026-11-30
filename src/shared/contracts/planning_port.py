from typing import Protocol

from ..results import ModuleResult
from ..schemas.allocation import ResourceAllocation
from ..schemas.environment import EnvironmentState
from ..schemas.inference import LogicalInferenceResult
from ..schemas.planning import ActionPlan, ValidationResult


class PlanningPort(Protocol):
    def generate_plan(
        self,
        snapshot: EnvironmentState,
        allocation: ResourceAllocation,
        inference: LogicalInferenceResult,
    ) -> ModuleResult[ActionPlan]: ...

    def validate_plan(
        self,
        snapshot: EnvironmentState,
        plan: ActionPlan,
    ) -> ModuleResult[ValidationResult]: ...
