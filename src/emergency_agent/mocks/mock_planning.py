from ..shared.results import ModuleResult, ResultStatus
from ..shared.schemas.allocation import ResourceAllocation
from ..shared.schemas.environment import EnvironmentState
from ..shared.schemas.inference import LogicalInferenceResult
from ..shared.schemas.planning import ActionPlan, PlanningAction, ValidationResult


class MockPlanner:
    def generate_plan(
        self,
        snapshot: EnvironmentState,
        allocation: ResourceAllocation,
        inference: LogicalInferenceResult,
    ) -> ModuleResult[ActionPlan]:
        actions: list[PlanningAction] = []
        for index, assignment in enumerate(allocation.assignments, start=1):
            if assignment.staff_id:
                actions.append(
                    PlanningAction(
                        action_id=f"A{index}",
                        action_type="AssignDoctor",
                        patient_id=assignment.patient_id,
                        staff_id=assignment.staff_id,
                        preconditions=[
                            f"PatientWaiting({assignment.patient_id})",
                            f"Available({assignment.staff_id})",
                        ],
                        effects=[
                            f"DoctorAssigned({assignment.patient_id},{assignment.staff_id})"
                        ],
                    )
                )
            elif assignment.resource_id:
                actions.append(
                    PlanningAction(
                        action_id=f"A{index}",
                        action_type="ReserveICUBed",
                        patient_id=assignment.patient_id,
                        resource_id=assignment.resource_id,
                        preconditions=[
                            f"RequiresICU({assignment.patient_id})",
                            f"Available({assignment.resource_id})",
                        ],
                        effects=[
                            f"PatientAssignedToICU({assignment.patient_id})",
                            f"NotAvailable({assignment.resource_id})",
                        ],
                    )
                )

        plan = ActionPlan(
            plan_id=f"PLAN-{snapshot.revision}",
            state_revision=snapshot.revision,
            allocation_id=allocation.allocation_id,
            actions=actions,
            valid=True,
            estimated_steps=len(actions),
        )
        return ModuleResult(status=ResultStatus.OK, data=plan)

    def validate_plan(
        self,
        snapshot: EnvironmentState,
        plan: ActionPlan,
    ) -> ModuleResult[ValidationResult]:
        if plan.state_revision != snapshot.revision:
            return ModuleResult(
                status=ResultStatus.INVALID,
                data=ValidationResult(
                    valid=False,
                    unsatisfied_preconditions=["StaleStateRevision"],
                    trace=["Plan revision differs from environment revision."],
                ),
            )
        return ModuleResult(
            status=ResultStatus.OK,
            data=ValidationResult(valid=True, trace=["All mock actions are applicable."]),
        )
