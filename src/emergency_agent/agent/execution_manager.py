from ..shared.schemas.execution import ExecutionResult, ExecutionStatus
from ..shared.schemas.planning import ActionPlan


class ExecutionManager:
    def __init__(self) -> None:
        self._next_action = 0

    def start(self, plan: ActionPlan) -> ExecutionResult:
        self._next_action = 0
        return self.execute_next(plan)

    def execute_next(self, plan: ActionPlan) -> ExecutionResult:
        if self._next_action >= len(plan.actions):
            return ExecutionResult(
                plan_id=plan.plan_id,
                status=ExecutionStatus.COMPLETED,
                state_revision=plan.state_revision,
            )

        action = plan.actions[self._next_action]
        self._next_action += 1
        return ExecutionResult(
            plan_id=plan.plan_id,
            action_id=action.action_id,
            status=ExecutionStatus.RUNNING,
            state_revision=plan.state_revision,
            effects_applied=list(action.effects),
        )
