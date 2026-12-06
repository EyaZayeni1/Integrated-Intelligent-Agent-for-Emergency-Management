from shared.schemas.allocation import AllocationResult, ResourceAllocation
from shared.schemas.inference import LogicalInferenceResult
from shared.schemas.planning import ActionPlan
from shared.schemas.prediction import RiskPrediction


class BeliefState:
    def __init__(self) -> None:
        self.predictions: list[RiskPrediction] = []
        self.prediction_inputs: dict[str, tuple[object, ...]] = {}
        self.inference: LogicalInferenceResult | None = None
        self.allocation: ResourceAllocation | None = None
        self.allocation_result: AllocationResult | None = None
        self.plan: ActionPlan | None = None
