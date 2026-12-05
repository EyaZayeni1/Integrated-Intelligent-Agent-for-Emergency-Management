"""Independent check that an allocation respects availability and constraints.

This does not trust the search: it replays the assignments on the snapshot
and lists every violation. The service runs it on every result, and Member 6
can call it to see whether an older allocation is still valid after a change.
"""

from __future__ import annotations

from shared.schemas.allocation import ResourceAllocation
from shared.schemas.environment import EnvironmentState

from .problem import BED_TYPES, FINAL_STATUSES, remaining_capacity


def validate_allocation(
    snapshot: EnvironmentState,
    allocation: ResourceAllocation,
) -> list[str]:
    """Return the list of violations (empty list = valid)."""
    problems: list[str] = []
    if allocation.state_revision != snapshot.revision:
        problems.append(
            f"Stale allocation: revision {allocation.state_revision}, "
            f"snapshot is {snapshot.revision}."
        )

    patients = {p.id: p for p in snapshot.patients}
    staff = {s.id: s for s in snapshot.staff}
    resources = {r.id: r for r in snapshot.resources}
    free = remaining_capacity(snapshot)
    new_bed: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()

    for a in allocation.assignments:
        patient = patients.get(a.patient_id)
        if patient is None:
            problems.append(f"Unknown patient {a.patient_id}.")
            continue
        if patient.status in FINAL_STATUSES:
            problems.append(f"{a.patient_id} is {patient.status.value}.")
        if a.staff_id is None and a.resource_id is None:
            problems.append(f"Empty assignment for {a.patient_id}.")

        for item_id in (a.staff_id, a.resource_id):
            if item_id is None:
                continue
            if (a.patient_id, item_id) in seen or (
                item_id in patient.assigned_staff_ids
                or item_id in patient.assigned_resource_ids
            ):
                problems.append(f"{item_id} assigned twice to {a.patient_id}.")
            seen.add((a.patient_id, item_id))

        if a.staff_id is not None:
            member = staff.get(a.staff_id)
            if member is None:
                problems.append(f"Unknown staff {a.staff_id}.")
            elif member.role != "doctor":
                problems.append(f"{a.staff_id} is not a doctor.")
            elif free.get(a.staff_id, 0) <= 0:
                problems.append(f"{a.staff_id} is unavailable or above capacity.")
            else:
                free[a.staff_id] -= 1

        if a.resource_id is not None:
            resource = resources.get(a.resource_id)
            if resource is None:
                problems.append(f"Unknown resource {a.resource_id}.")
                continue
            if free.get(a.resource_id, 0) <= 0:
                problems.append(f"{a.resource_id} is unavailable or already occupied.")
            else:
                free[a.resource_id] -= 1
            if resource.type.value in BED_TYPES:
                existing_beds = [
                    resources[r]
                    for r in patient.assigned_resource_ids
                    if r in resources and resources[r].type.value in BED_TYPES
                ]
                is_icu_upgrade = (
                    resource.type.value == "icu_bed"
                    and bool(existing_beds)
                    and all(bed.type.value == "emergency_bed" for bed in existing_beds)
                )
                if (
                    (existing_beds and not is_icu_upgrade)
                    or a.patient_id in new_bed
                ):
                    problems.append(f"{a.patient_id} would occupy two beds.")
                new_bed[a.patient_id] = a.resource_id
    return problems
