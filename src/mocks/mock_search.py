import time

from shared.errors import ErrorCode, ModuleError
from shared.results import ModuleResult, ResultStatus
from shared.schemas.allocation import (
    AllocationResult,
    ResourceAssignment,
    ResourceAllocation,
    SearchStatistics,
    SearchStrategy,
)
from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import LogicalInferenceResult


class MockAllocator:
    def allocate(
        self,
        snapshot: EnvironmentState,
        inference: LogicalInferenceResult,
        strategy: str = "a_star",
    ) -> ModuleResult[AllocationResult]:
        start = time.perf_counter()
        assignments: list[ResourceAssignment] = []

        doctors = [staff for staff in snapshot.staff if staff.available]
        icu_beds = [
            resource
            for resource in snapshot.resources
            if resource.type.value == "icu_bed" and resource.available
        ]
        critical_patients = {
            fact.arguments[0]
            for fact in inference.conclusions
            if fact.predicate == "CriticalRisk"
        }
        patients = {patient.id: patient for patient in snapshot.patients}
        staff_by_id = {staff.id: staff for staff in snapshot.staff}
        resources_by_id = {resource.id: resource for resource in snapshot.resources}
        unallocated_critical: list[str] = []

        for patient_id in sorted(critical_patients):
            patient = patients.get(patient_id)
            if patient is None:
                unallocated_critical.append(patient_id)
                continue

            already_has_icu = any(
                resource_id in resources_by_id
                and resources_by_id[resource_id].type.value == "icu_bed"
                for resource_id in patient.assigned_resource_ids
            )
            if already_has_icu:
                continue

            already_has_staff = any(
                staff_id in staff_by_id and staff_by_id[staff_id].role == "doctor"
                for staff_id in patient.assigned_staff_ids
            )
            if not already_has_staff and doctors:
                doctor = doctors.pop(0)
                assignments.append(
                    ResourceAssignment(
                        patient_id=patient_id,
                        staff_id=doctor.id,
                        requirement="cardiologist",
                    )
                )
            if icu_beds:
                bed = icu_beds.pop(0)
                assignments.append(
                    ResourceAssignment(
                        patient_id=patient_id,
                        resource_id=bed.id,
                        requirement="icu",
                    )
                )
            else:
                unallocated_critical.append(patient_id)

        elapsed = (time.perf_counter() - start) * 1000
        if unallocated_critical:
            return ModuleResult(
                status=ResultStatus.ERROR,
                errors=[
                    ModuleError(
                        code=ErrorCode.NO_FEASIBLE_ALLOCATION,
                        message=(
                            "No available ICU bed satisfies the critical requirement "
                            f"for: {', '.join(sorted(unallocated_critical))}."
                        ),
                    )
                ],
            )

        search_strategy = (
            SearchStrategy.A_STAR
            if strategy == "a_star"
            else SearchStrategy.UCS
        )
        allocation = ResourceAllocation(
            allocation_id=f"ALLOC-{snapshot.revision}",
            state_revision=snapshot.revision,
            assignments=assignments,
            estimated_cost=float(len(assignments)),
            strategy_used=search_strategy,
            valid=True,
        )
        data = AllocationResult(
            allocation=allocation,
            statistics=SearchStatistics(
                explored_states=max(1, len(snapshot.patients)),
                generated_states=max(1, len(assignments)),
                execution_time_ms=elapsed,
                solution_cost=float(len(assignments)),
                queue_peak_size=len(assignments),
            ),
            trace=["Mock allocator checked critical requirements and availability."],
        )
        return ModuleResult(status=ResultStatus.OK, data=data)
