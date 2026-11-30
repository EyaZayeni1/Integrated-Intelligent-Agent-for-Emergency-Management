from typing import Protocol

from ..results import ModuleResult
from ..schemas.environment import EnvironmentState
from ..schemas.inference import LogicalInferenceResult
from ..schemas.prediction import RiskPrediction


class ReasoningPort(Protocol):
    def rebuild(
        self,
        snapshot: EnvironmentState,
        predictions: list[RiskPrediction],
    ) -> ModuleResult[LogicalInferenceResult]: ...

    def query(self, query: str) -> ModuleResult[LogicalInferenceResult]: ...
