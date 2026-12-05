from dataclasses import dataclass, field

from shared.contracts.allocation_port import ResourceAllocationPort
from shared.contracts.environment_port import EnvironmentPort
from shared.contracts.planning_port import PlanningPort
from shared.contracts.prediction_port import RiskPredictionPort
from shared.contracts.reasoning_port import ReasoningPort
from shared.errors import ErrorCode, ModuleError
from shared.results import ModuleResult, ResultStatus
from shared.schemas.allocation import AllocationResult
from shared.schemas.events import EnvironmentEvent
from shared.schemas.execution import ExecutionResult, ExecutionStatus
from shared.schemas.inference import LogicalInferenceResult
from shared.schemas.planning import ActionPlan
from shared.schemas.prediction import RiskPrediction
from .belief_state import BeliefState
from .execution_manager import ExecutionManager
from .monitor import EnvironmentMonitor


@dataclass
class AgentResponse:
    snapshot_revision: int
    predictions: list[RiskPrediction]
    inference: LogicalInferenceResult | None
    allocation: AllocationResult | None
    plan: ActionPlan | None
    execution: ExecutionResult | None
    replanned: bool
    message: str
    errors: list[ModuleError] = field(default_factory=list)


class AgentController:
    def __init__(
        self,
        environment: EnvironmentPort,
        reasoning: ReasoningPort,
        prediction: RiskPredictionPort,
        allocator: ResourceAllocationPort,
        planner: PlanningPort,
    ) -> None:
        self.environment = environment
        self.reasoning = reasoning
        self.prediction = prediction
        self.allocator = allocator
        self.planner = planner
        self.beliefs = BeliefState()
        self.monitor = EnvironmentMonitor()
        self.execution = ExecutionManager()

    def run_cycle(self) -> AgentResponse:
        return self._decide(replanned=False)

    def process_event(self, event: EnvironmentEvent) -> AgentResponse:
        event_result = self.environment.apply_event(event)
        if event_result.status != ResultStatus.OK:
            return AgentResponse(
                snapshot_revision=self.environment.get_snapshot().revision,
                predictions=self.beliefs.predictions,
                inference=self.beliefs.inference,
                allocation=None,
                plan=None,
                execution=None,
                replanned=False,
                message="Event could not be applied.",
                errors=event_result.errors,
            )

        replanned = self.beliefs.inference is not None
        self.execution.cancel_pending()
        return self._decide(replanned=replanned)

    def execute_next_action(self) -> ExecutionResult:
        plan = self.execution.pending_plan
        if plan is None:
            raise RuntimeError("No plan is available.")
        snapshot = self.environment.get_snapshot()
        validation = self.planner.validate_plan(snapshot, plan)
        if (
            validation.status != ResultStatus.OK
            or validation.data is None
            or not validation.data.valid
        ):
            self.execution.cancel_pending()
            self.beliefs.plan = None
            return ExecutionResult(
                plan_id=plan.plan_id,
                action_id=plan.actions[0].action_id if plan.actions else None,
                status=ExecutionStatus.INVALIDATED,
                state_revision=snapshot.revision,
                errors=validation.errors
                or [
                    ModuleError(
                        code=ErrorCode.STALE_STATE,
                        message="The remaining plan is no longer valid for the current environment.",
                    )
                ],
            )
        result = self.execution.execute_next(self.environment)
        self.beliefs.plan = self.execution.pending_plan
        return result

    def _decide(self, replanned: bool) -> AgentResponse:
        snapshot = self.environment.get_snapshot()

        predictions: list[RiskPrediction] = []
        for patient in snapshot.patients:
            if patient.status.value not in {"transferred", "discharged"}:
                predictions.extend(self.prediction.predict_all(patient))
        self.beliefs.predictions = predictions

        reasoning_snapshot = snapshot.model_copy(deep=True)
        for patient in reasoning_snapshot.patients:
            patient.physiological_history = patient.physiological_history[-1:]
        inference_result = self.reasoning.rebuild(reasoning_snapshot, predictions)
        if inference_result.status != ResultStatus.OK or inference_result.data is None:
            return AgentResponse(
                snapshot_revision=snapshot.revision,
                predictions=predictions,
                inference=None,
                allocation=None,
                plan=None,
                execution=None,
                replanned=replanned,
                message="Reasoning failed.",
                errors=inference_result.errors,
            )

        inference = inference_result.data
        self.beliefs.inference = inference

        allocation_result = self.allocator.allocate(
            snapshot,
            inference,
            strategy="a_star",
        )
        if allocation_result.status != ResultStatus.OK or allocation_result.data is None:
            self.beliefs.allocation = None
            self.beliefs.plan = None
            self.execution.cancel_pending()
            return AgentResponse(
                snapshot_revision=snapshot.revision,
                predictions=predictions,
                inference=inference,
                allocation=allocation_result.data,
                plan=None,
                execution=None,
                replanned=replanned,
                message="No feasible resource allocation.",
                errors=allocation_result.errors,
            )

        allocation_result_data = allocation_result.data
        allocation = allocation_result_data.allocation
        if allocation is None:
            return AgentResponse(
                snapshot_revision=snapshot.revision,
                predictions=predictions,
                inference=inference,
                allocation=None,
                plan=None,
                execution=None,
                replanned=replanned,
                message="Search returned no allocation.",
            )

        plan_invalid = (
            self.beliefs.plan is not None
            and not self.monitor.validate_plan(
                snapshot,
                self.beliefs.plan,
                self.beliefs.allocation,
            )
        )

        self.beliefs.allocation = allocation
        plan_result = self.planner.generate_plan(snapshot, allocation, inference)
        if plan_result.status != ResultStatus.OK or plan_result.data is None:
            self.beliefs.plan = None
            self.execution.cancel_pending()
            return AgentResponse(
                snapshot_revision=snapshot.revision,
                predictions=predictions,
                inference=inference,
                allocation=allocation_result_data,
                plan=None,
                execution=None,
                replanned=replanned,
                message="Plan generation failed.",
                errors=plan_result.errors,
            )

        plan = plan_result.data
        validation_result = self.planner.validate_plan(snapshot, plan)
        if (
            validation_result.status not in {ResultStatus.OK, ResultStatus.INVALID}
            or validation_result.data is None
            or not validation_result.data.valid
        ):
            self.beliefs.plan = None
            self.execution.cancel_pending()
            return AgentResponse(
                snapshot_revision=snapshot.revision,
                predictions=predictions,
                inference=inference,
                allocation=allocation_result_data,
                plan=None,
                execution=None,
                replanned=replanned,
                message="Generated plan is invalid.",
                errors=validation_result.errors,
            )

        self.beliefs.plan = plan
        execution = self.execution.start(plan, self.environment)
        self.beliefs.plan = self.execution.pending_plan
        if replanned or plan_invalid:
            replanned = True

        return AgentResponse(
            snapshot_revision=snapshot.revision,
            predictions=predictions,
            inference=inference,
            allocation=allocation_result_data,
            plan=plan,
            execution=execution,
            replanned=replanned,
            message="Decision cycle completed.",
        )
