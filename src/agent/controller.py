from dataclasses import dataclass, field

from shared.contracts.allocation_port import ResourceAllocationPort
from shared.contracts.environment_port import EnvironmentPort
from shared.contracts.planning_port import PlanningPort
from shared.contracts.prediction_port import RiskPredictionPort
from shared.contracts.reasoning_port import ReasoningPort
from shared.errors import ErrorCode, ModuleError
from shared.results import ResultStatus
from shared.schemas.allocation import AllocationResult
from shared.schemas.environment import EnvironmentState
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.execution import ExecutionResult, ExecutionStatus
from shared.schemas.inference import LogicalInferenceResult
from shared.schemas.patient import Patient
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
        previous_snapshot = self.environment.get_snapshot()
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

        snapshot = self.environment.get_snapshot()
        if self.beliefs.inference is None or self._event_affects_decision(
            event, previous_snapshot, snapshot
        ):
            replanned = self.beliefs.inference is not None
            self.execution.cancel_pending()
            self.beliefs.plan = None
            return self._decide(replanned=replanned)

        pending = self.execution.pending_plan
        rebased_plan = (
            pending.model_copy(update={"state_revision": snapshot.revision}, deep=True)
            if pending is not None
            else None
        )
        rebased_allocation = (
            self.beliefs.allocation.model_copy(
                update={"state_revision": snapshot.revision}, deep=True
            )
            if self.beliefs.allocation is not None
            else None
        )

        if rebased_plan is not None:
            plan_validation = self.planner.validate_plan(snapshot, rebased_plan)
            plan_is_valid = (
                plan_validation.status == ResultStatus.OK
                and plan_validation.data is not None
                and plan_validation.data.valid
                and self.monitor.validate_plan(
                    snapshot, rebased_plan, rebased_allocation
                )
            )
            if not plan_is_valid:
                self.execution.cancel_pending()
                self.beliefs.plan = None
                return self._decide(replanned=True)
            self.execution.replace_pending(rebased_plan)
            self.beliefs.plan = rebased_plan
        else:
            self.beliefs.plan = None

        self.beliefs.allocation = rebased_allocation
        if self.beliefs.allocation_result is not None:
            self.beliefs.allocation_result = self.beliefs.allocation_result.model_copy(
                update={"allocation": rebased_allocation}, deep=True
            )
        return AgentResponse(
            snapshot_revision=snapshot.revision,
            predictions=self.beliefs.predictions,
            inference=self.beliefs.inference,
            allocation=self.beliefs.allocation_result,
            plan=rebased_plan,
            execution=None,
            replanned=False,
            message=(
                "Event applied; the current plan remains valid."
                if rebased_plan is not None
                else "Event applied; no current plan was affected."
            ),
        )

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
        revision = self.environment.get_snapshot().revision
        if self.beliefs.allocation is not None:
            self.beliefs.allocation = self.beliefs.allocation.model_copy(
                update={"state_revision": revision}, deep=True
            )
        if self.beliefs.allocation_result is not None:
            allocation = self.beliefs.allocation_result.allocation
            if allocation is not None:
                allocation = allocation.model_copy(
                    update={"state_revision": revision}, deep=True
                )
            self.beliefs.allocation_result = self.beliefs.allocation_result.model_copy(
                update={"allocation": allocation}, deep=True
            )
        return result

    @staticmethod
    def _prediction_signature(patient: Patient) -> tuple[object, ...]:
        return (
            patient.age,
            patient.sex,
            tuple(patient.symptoms),
            tuple(
                (
                    measurement.timestamp,
                    measurement.heart_rate,
                    measurement.systolic_blood_pressure,
                    measurement.oxygen_saturation,
                    measurement.temperature_celsius,
                    measurement.respiratory_rate,
                )
                for measurement in patient.physiological_history
            ),
        )

    def _predict_for_snapshot(
        self, snapshot: EnvironmentState
    ) -> list[RiskPrediction]:
        previous_by_patient: dict[str, list[RiskPrediction]] = {}
        for prediction in self.beliefs.predictions:
            previous_by_patient.setdefault(prediction.patient_id, []).append(prediction)

        predictions: list[RiskPrediction] = []
        current_inputs: dict[str, tuple[object, ...]] = {}
        for patient in snapshot.patients:
            if patient.status.value in {"transferred", "discharged"}:
                continue
            signature = self._prediction_signature(patient)
            current_inputs[patient.id] = signature
            cached = previous_by_patient.get(patient.id)
            if (
                self.beliefs.prediction_inputs.get(patient.id) == signature
                and cached
            ):
                predictions.extend(item.model_copy(deep=True) for item in cached)
            else:
                predictions.extend(self.prediction.predict_all(patient))
        self.beliefs.prediction_inputs = current_inputs
        return predictions

    def _event_affects_decision(
        self,
        event: EnvironmentEvent,
        previous: EnvironmentState,
        current: EnvironmentState,
    ) -> bool:
        if event.type in {
            EnvironmentEventType.PATIENT_ADDED,
            EnvironmentEventType.PATIENT_UPDATED,
            EnvironmentEventType.PATIENT_STATUS_CHANGED,
        }:
            return True
        inference = self.beliefs.inference
        if inference is None:
            return True
        conclusions = inference.conclusions
        has_icu_need = any(fact.predicate == "RequiresICU" for fact in conclusions)
        has_emergency_bed_need = any(
            fact.predicate == "RequiresEmergencyBed" for fact in conclusions
        )
        has_doctor_need = any(
            fact.predicate
            in {
                "CriticalRisk",
                "HighRisk",
                "RequiresGeneralDoctor",
                "RequiresSpecialist",
            }
            for fact in conclusions
        )
        pending = self.execution.pending_plan
        planned_entities = {
            entity_id
            for action in (pending.actions if pending else [])
            for entity_id in (action.staff_id, action.resource_id)
            if entity_id is not None
        }
        allocated_entities = {
            entity_id
            for assignment in (
                self.beliefs.allocation.assignments
                if self.beliefs.allocation is not None
                else []
            )
            for entity_id in (assignment.staff_id, assignment.resource_id)
            if entity_id is not None
        }
        if event.entity_id in planned_entities | allocated_entities:
            return True

        before_resources = {item.id: item for item in previous.resources}
        after_resources = {item.id: item for item in current.resources}
        if event.entity_id in before_resources and event.entity_id in after_resources:
            old_resource = before_resources[event.entity_id]
            new_resource = after_resources[event.entity_id]
            if old_resource.available == new_resource.available:
                return False
            if new_resource.type.value == "icu_bed":
                return has_icu_need
            if new_resource.type.value == "emergency_bed":
                return has_emergency_bed_need
            return False

        before_staff = {item.id: item for item in previous.staff}
        after_staff = {item.id: item for item in current.staff}
        if event.entity_id in before_staff and event.entity_id in after_staff:
            old_staff = before_staff[event.entity_id]
            new_staff = after_staff[event.entity_id]
            return (
                old_staff.available != new_staff.available
                and new_staff.role.lower() == "doctor"
                and has_doctor_need
            )

        if event.type in {
            EnvironmentEventType.RESOURCE_ASSIGNED,
            EnvironmentEventType.RESOURCE_RELEASED,
        }:
            changed_entities = {
                str(event.payload[key])
                for key in ("staff_id", "resource_id")
                if event.payload.get(key) is not None
            }
            if changed_entities & (planned_entities | allocated_entities):
                return True
            patient_id = str(event.payload.get("patient_id", event.entity_id))
            return any(
                patient_id in fact.arguments
                and fact.predicate
                in {
                    "RequiresICU",
                    "RequiresEmergencyBed",
                    "RequiresGeneralDoctor",
                    "RequiresSpecialist",
                    "CriticalRisk",
                    "HighRisk",
                }
                for fact in conclusions
            )

        return has_icu_need or has_emergency_bed_need or has_doctor_need

    def _decide(self, replanned: bool) -> AgentResponse:
        snapshot = self.environment.get_snapshot()

        predictions = self._predict_for_snapshot(snapshot)
        self.beliefs.predictions = predictions

        reasoning_snapshot = snapshot.model_copy(deep=True)
        for patient in reasoning_snapshot.patients:
            patient.physiological_history = patient.physiological_history[-1:]
        inference_result = self.reasoning.rebuild(reasoning_snapshot, predictions)
        if inference_result.status != ResultStatus.OK or inference_result.data is None:
            self.beliefs.inference = None
            self.beliefs.allocation = None
            self.beliefs.allocation_result = None
            self.beliefs.plan = None
            self.execution.cancel_pending()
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
        if (
            allocation_result.status
            not in {ResultStatus.OK, ResultStatus.DEGRADED}
            or allocation_result.data is None
        ):
            self.beliefs.allocation = (
                allocation_result.data.allocation
                if allocation_result.data is not None
                else None
            )
            self.beliefs.allocation_result = allocation_result.data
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
        self.beliefs.allocation_result = allocation_result_data
        if allocation is None or not allocation.valid:
            self.beliefs.allocation = None
            self.beliefs.plan = None
            self.execution.cancel_pending()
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
            self.beliefs.allocation_result = allocation_result_data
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
                errors=[*allocation_result.errors, *plan_result.errors],
            )

        plan = plan_result.data
        validation_result = self.planner.validate_plan(snapshot, plan)
        if (
            validation_result.status not in {ResultStatus.OK, ResultStatus.INVALID}
            or validation_result.data is None
            or not validation_result.data.valid
        ):
            self.beliefs.allocation_result = allocation_result_data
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
                errors=[
                    *allocation_result.errors,
                    *validation_result.errors,
                    *(
                        [
                            ModuleError(
                                code=ErrorCode.PLAN_NOT_GENERATED,
                                message=(
                                    "; ".join(
                                        validation_result.data.unsatisfied_preconditions
                                    )
                                    or "The planner rejected its generated action plan."
                                ),
                            )
                        ]
                        if not validation_result.errors
                        else []
                    ),
                ],
            )

        if not plan.actions:
            self.beliefs.plan = None
            self.execution.cancel_pending()
            return AgentResponse(
                snapshot_revision=snapshot.revision,
                predictions=predictions,
                inference=inference,
                allocation=allocation_result_data,
                plan=plan,
                execution=None,
                replanned=replanned,
                message=(
                    "No actions are available; critical requirements remain unmet."
                    if allocation_result.status == ResultStatus.DEGRADED
                    else "No actions are required."
                ),
                errors=allocation_result.errors,
            )

        self.beliefs.plan = plan
        execution = self.execution.start(plan, self.environment)
        self.beliefs.plan = self.execution.pending_plan
        current_revision = self.environment.get_snapshot().revision
        self.beliefs.allocation = allocation.model_copy(
            update={"state_revision": current_revision}, deep=True
        )
        self.beliefs.allocation_result = allocation_result_data.model_copy(
            update={"allocation": self.beliefs.allocation}, deep=True
        )
        if replanned or plan_invalid:
            replanned = True

        return AgentResponse(
            snapshot_revision=snapshot.revision,
            predictions=predictions,
            inference=inference,
            allocation=self.beliefs.allocation_result,
            plan=plan,
            execution=execution,
            replanned=replanned,
            message=(
                "Decision cycle completed with unmet critical requirements."
                if allocation_result.status == ResultStatus.DEGRADED
                else "Decision cycle completed."
            ),
            errors=allocation_result.errors,
        )
