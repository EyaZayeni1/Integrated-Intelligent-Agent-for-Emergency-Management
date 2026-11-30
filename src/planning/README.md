# Member 5 - Planning and Decision Making

Implements `shared/contracts/planning_port.py` as `PlanningService` (drop-in
replacement for `mocks.MockPlanner`). It uses only the shared schemas and the
planning/input contracts; it does not touch `shared/`, `mocks/`, or other
members' packages. Educational simulation only: no real medical advice.

| File | Role |
|---|---|
| `actions.py` | Action catalogue: preconditions/effects for staff assignment, resource reservation, and patient status changes |
| `planner.py` | `generate_plan()` (allocation -> ordered `ActionPlan`) and `validate_plan()` (replay against a simulated snapshot) |

## Action catalogue

Action types map to Member 1's event vocabulary
(`environment/README.md`):

| Action type | Maps to event | Preconditions | Effects |
|---|---|---|---|
| `AssignDoctor(p,d)` / `AssignNurse(p,n)` | `resource_assigned` with `staff_id` | `PatientWaiting(p)` (or `PatientUnderTreatment(p)` for a later assignment), `Available(d)` | `DoctorAssigned(p,d)`, `PatientUnderTreatment(p)` |
| `ReserveICUBed(p,b)` | `resource_assigned` with `resource_id` | `RequiresICU(p)`, `Available(b)` | `PatientAssignedToICU(p)`, `NotAvailable(b)`, `PatientUnderTreatment(p)` |
| `AssignEmergencyBed(p,b)` | `resource_assigned` with `resource_id` | `RequiresEmergencyBed(p)` (when derived), `Available(b)` | `PatientAssignedToEmergencyBed(p)`, `NotAvailable(b)` |
| `AssignExaminationRoom` / `AttachVentilator` | `resource_assigned` with `resource_id` | `Available(r)` | `PatientAssignedToExaminationRoom(p)` / `PatientOnVentilator(p)`, `NotAvailable(r)` |
| `ChangePatientStatus(p,s)` | `patient_status_changed` | `PatientUnderTreatment(p)` | `PatientStatus(p,s)` |

`NotAvailable(x)` follows M1: `available == False`. A doctor is **not** marked
unavailable by one assignment (default capacity is two); beds/equipment are,
because they hold one patient.

## How it works

- `generate_plan(snapshot, allocation, inference)` iterates the allocation's
  assignments in order. Staff assignments come before resource reservations
  when both appear in one `ResourceAssignment`. IDs are checked against the
  snapshot; unknown IDs, stale revisions, or invalid allocations return a
  `ModuleResult` with `ModuleError` instead of raising.
- inference facts are cached per `plan_id`, so `validate_plan(snapshot, plan)`
  can check `RequiresICU(p)` and the other M2 conclusions without changing the
  shared `PlanningPort` signature. Without that cache the validator accepts
  reasoning facts as declared and says so in the trace.
- `validate_plan` replays each action on a simulated copy of the state
  (patients, link sets, availability, capacities, lifecycle). It reports
  `failed_action_index` and `unsatisfied_preconditions` for the first blocked
  action. Stale revisions, double assignments, a second bed for one patient,
  unavailable resources, and missing `RequiresICU` all fail validation.
- `ResultStatus.INVALID` is used for rejected plans so the controller can
  distinguish them from internal errors.

## Tests

From the repository root:

```powershell
python -m pytest tests/planning -q
python -m pytest -q        # full suite: 131 tests pass
```

## Coordination message to the team

> Team, M5 (Planning) is implemented in `src/planning/` against the unchanged
> `PlanningPort` contract. I need **no changes from anyone** and I touched no
> shared file. What I rely on (all verified in the current code):
>
> - **M2:** I use `RequiresICU(P)` as the precondition for reserving an ICU
>   bed, and `RequiresEmergencyBed(P)` for an emergency bed when it is
>   derived. `RequiresSpecialist(P, cardiology)` is available but I do not
>   need it for action selection because M4's allocation already names the
>   staff member. Please keep those fact formats stable (lowercase specialty
>   and risk levels), as offered. My validator rejects an ICU allocation for
>   a patient without `RequiresICU(P)`, which matches your R10 invariant.
> - **M4:** I read only `patient_id`, `staff_id`, and `resource_id` from
>   `ResourceAssignment`. The `requirement` string is informational and is
>   ignored for action selection, so your vocabulary can stay as it is. I
>   handle staff-only, resource-only, and combined assignments.
> - **M1:** I emit actions that map to `resource_assigned` and
>   `patient_status_changed` events with the payloads in your README, and I
>   replay the same lifecycle/capacity rules you documented (waiting ->
>   under_treatment, transfer/discharge frees everything, one bed per
>   patient, `available == False` when full or out of service). No change
>   needed.
> - **M6:** Swap `MockPlanner` for `PlanningService()` in `composition.py`
>   when you integrate; `AgentController` already calls `generate_plan` then
>   `validate_plan`. FYI: `ExecutionManager` currently only reports an
>   action's effects — if the demo needs executed actions to actually mutate
>   the environment, those actions must be applied as events with
>   `source="agent"`, which is outside my package.
>
> The full test suite passes with `PlanningService` substituted for the mock.
