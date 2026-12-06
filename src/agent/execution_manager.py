from datetime import datetime
from uuid import uuid4

from shared.contracts.environment_port import EnvironmentPort
from shared.errors import ErrorCode, ModuleError
from shared.results import ResultStatus
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.execution import ExecutionResult, ExecutionStatus
from shared.schemas.planning import ActionPlan, PlanningAction


class ExecutionManager:
    def __init__(self) -> None:
        self._pending_plan: ActionPlan | None = None

    @property
    def pending_plan(self) -> ActionPlan | None:
        return self._pending_plan.model_copy(deep=True) if self._pending_plan else None

    def cancel_pending(self) -> None:
        self._pending_plan = None

    def replace_pending(self, plan: ActionPlan) -> None:
        self._pending_plan = plan.model_copy(deep=True)

    def start(
        self,
        plan: ActionPlan,
        environment: EnvironmentPort,
    ) -> ExecutionResult:
        self._pending_plan = plan.model_copy(deep=True)
        return self.execute_next(environment)

    def execute_next(self, environment: EnvironmentPort) -> ExecutionResult:
        plan = self._pending_plan
        if plan is None:
            raise RuntimeError("No plan is available for execution.")
        if not plan.actions:
            self._pending_plan = None
            return ExecutionResult(
                plan_id=plan.plan_id,
                status=ExecutionStatus.COMPLETED,
                state_revision=environment.get_snapshot().revision,
            )

        action = plan.actions[0]
        event = self._event_for(action)
        if event is None:
            self._pending_plan = None
            return ExecutionResult(
                plan_id=plan.plan_id,
                action_id=action.action_id,
                status=ExecutionStatus.FAILED,
                state_revision=environment.get_snapshot().revision,
                errors=[
                    ModuleError(
                        code=ErrorCode.INVALID_INPUT,
                        message=f"Action {action.action_type!r} cannot be mapped to an environment event.",
                    )
                ],
            )

        result = environment.apply_event(event)
        snapshot = environment.get_snapshot()
        if result.status != ResultStatus.OK or result.data is None:
            self._pending_plan = None
            errors = result.errors or [
                ModuleError(
                    code=ErrorCode.INTERNAL_ERROR,
                    message=f"Environment rejected action {action.action_id} without an error detail.",
                )
            ]
            return ExecutionResult(
                plan_id=plan.plan_id,
                action_id=action.action_id,
                status=ExecutionStatus.FAILED,
                state_revision=snapshot.revision,
                errors=errors,
            )

        remaining = plan.actions[1:]
        self._pending_plan = (
            plan.model_copy(
                update={
                    "state_revision": result.data.revision,
                    "actions": remaining,
                    "estimated_steps": len(remaining),
                },
                deep=True,
            )
            if remaining
            else None
        )
        return ExecutionResult(
            plan_id=plan.plan_id,
            action_id=action.action_id,
            status=ExecutionStatus.RUNNING if remaining else ExecutionStatus.COMPLETED,
            state_revision=result.data.revision,
            effects_applied=list(action.effects),
        )

    @staticmethod
    def _event_for(action: PlanningAction) -> EnvironmentEvent | None:
        if action.patient_id is None:
            return None

        if action.staff_id is not None or action.resource_id is not None:
            payload: dict[str, str] = {"patient_id": action.patient_id}
            if action.staff_id is not None:
                payload["staff_id"] = action.staff_id
            if action.resource_id is not None:
                payload["resource_id"] = action.resource_id
            release_effects = [
                effect
                for effect in action.effects
                if effect.startswith("PatientResourceReleased(")
                and effect.endswith(")")
            ]
            if release_effects:
                if len(release_effects) != 1:
                    return None
                arguments = release_effects[0][
                    len("PatientResourceReleased(") : -1
                ].split(",")
                if len(arguments) != 2 or arguments[0] != action.patient_id:
                    return None
                payload["release_resource_id"] = arguments[1]
            event_type = EnvironmentEventType.RESOURCE_ASSIGNED
        else:
            status_effect = next(
                (
                    effect
                    for effect in action.effects
                    if effect.startswith("PatientStatus(") and effect.endswith(")")
                ),
                None,
            )
            if status_effect is None:
                return None
            arguments = status_effect[len("PatientStatus(") : -1].split(",")
            if len(arguments) != 2 or arguments[0] != action.patient_id:
                return None
            event_type = EnvironmentEventType.PATIENT_STATUS_CHANGED
            payload = {"status": arguments[1]}

        return EnvironmentEvent(
            event_id=f"AGENT-{uuid4()}",
            type=event_type,
            timestamp=datetime.now(),
            entity_id=action.patient_id,
            payload=payload,
            source="agent",
        )
