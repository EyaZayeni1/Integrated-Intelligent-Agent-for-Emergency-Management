from shared.schemas.allocation import ResourceAllocation
from shared.schemas.environment import EnvironmentState
from shared.schemas.planning import ActionPlan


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

        patients = {patient.id: patient for patient in snapshot.patients}
        resources = {resource.id: resource for resource in snapshot.resources}
        staff_members = {staff.id: staff for staff in snapshot.staff}
        resource_owners: dict[str, str] = {}
        staff_assignments: dict[str, set[str]] = {}

        for assignment in allocation.assignments:
            patient = patients.get(assignment.patient_id)
            if patient is None:
                return False

            if assignment.resource_id:
                resource = resources.get(assignment.resource_id)
                if resource is None:
                    return False
                owner = resource_owners.setdefault(resource.id, assignment.patient_id)
                if owner != assignment.patient_id:
                    return False
                if (
                    not resource.available
                    and resource.id not in patient.assigned_resource_ids
                ):
                    return False

            if assignment.staff_id:
                staff = staff_members.get(assignment.staff_id)
                if staff is None:
                    return False
                if (
                    not staff.available
                    and assignment.patient_id not in staff.assigned_patient_ids
                ):
                    return False
                staff_assignments.setdefault(staff.id, set()).add(assignment.patient_id)

        max_per_doctor = snapshot.constraints.get("max_patients_per_doctor", 2)
        if (
            isinstance(max_per_doctor, bool)
            or not isinstance(max_per_doctor, int)
            or max_per_doctor < 1
        ):
            return False
        for staff_id, assigned_patients in staff_assignments.items():
            staff = staff_members[staff_id]
            resulting_load = len(set(staff.assigned_patient_ids) | assigned_patients)
            if resulting_load > max_per_doctor:
                return False
        return True
