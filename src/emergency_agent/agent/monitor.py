from ..shared.schemas.environment import EnvironmentState
from ..shared.schemas.planning import ActionPlan
from ..shared.schemas.allocation import ResourceAllocation


class EnvironmentMonitor:
    def validate_plan(
        self,
        snapshot: EnvironmentState,
        plan: ActionPlan,
        allocation: ResourceAllocation | None,
    ) -> bool:
        if plan.state_revision != snapshot.revision:
            return False
        if allocation is None or allocation.state_revision != snapshot.revision:
            return False

        for assignment in allocation.assignments:
            if assignment.resource_id:
                resource = next(
                    (
                        item
                        for item in snapshot.resources
                        if item.id == assignment.resource_id
                    ),
                    None,
                )
                if resource is None or not resource.available:
                    return False

            if assignment.staff_id:
                staff = next(
                    (
                        item
                        for item in snapshot.staff
                        if item.id == assignment.staff_id
                    ),
                    None,
                )
                if staff is None or not staff.available:
                    return False
        return True
