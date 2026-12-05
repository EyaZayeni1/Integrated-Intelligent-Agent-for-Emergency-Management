# Member 4 - Search and Resource Allocation

Implements `shared/contracts/allocation_port.py` as `AllocationService`
(drop-in replacement for `mocks.MockAllocator`). It uses only the shared
schemas and contracts; it does not modify `shared/`, `mocks/` or another
member's package. Educational simulation only: no real medical advice.

| File | Role |
|---|---|
| `problem.py` | Problem formalisation: requirements from M2's conclusions, capacities from M1's snapshot |
| `costs.py` | Cost function and A* heuristic (documented below) |
| `algorithms.py` | One best-first engine: UCS (`g`) and A* (`g + h`), with statistics |
| `validation.py` | `validate_allocation()`: independent check of availability and capacity |
| `service.py` | `AllocationService.allocate()` and `compare_strategies()` |
| `demo.py` | Allocation examples and the UCS vs A* comparison (`python -m search.demo`) |

## Usage

```python
from search import AllocationService

allocator = AllocationService()             # critical patients only (same scope as the mock)
allocator = AllocationService(scope="all")  # every patient with a requirement
result = allocator.allocate(snapshot, inference, strategy="a_star")  # or "ucs"
both = allocator.compare_strategies(snapshot, inference)             # {"ucs": ..., "a_star": ...}
```

| `status` | When | `data` | `errors` |
|---|---|---|---|
| `ok` | every critical requirement is met (others may wait, see trace) | allocation | none |
| `degraded` | a critical requirement cannot be met (e.g. ICU out of service) | best partial allocation | `NO_FEASIBLE_ALLOCATION` |
| `invalid` | unknown strategy or scope | none | `INVALID_INPUT` |
| `error` | search limit reached or unexpected exception (never raised) | statistics | `INTERNAL_ERROR` |

`ResourceAssignment.requirement` holds the M2 fact it satisfies, for example
`RequiresICU(P1)` or `RequiresSpecialist(P1,cardiology)`. A doctor assignment
always comes before the bed assignment of the same patient, and critical
patients come first.

## Inputs

**From M2 (`LogicalInferenceResult.conclusions`)**

| Fact | Meaning for M4 |
|---|---|
| `RequiresICU(p)` | needs one `icu_bed` |
| `RequiresEmergencyBed(p)` | needs one `emergency_bed` (ignored if `RequiresICU(p)` also holds) |
| `RequiresSpecialist(p, s)` | needs a doctor of specialty `s` |
| `RequiresGeneralDoctor(p)` | needs a doctor of specialty `general` |
| `CriticalRisk(p)` | priority critical; also needs *some* doctor if no doctor fact exists |
| `HighRisk(p)`, `RequiresUrgentEvaluation(p)` | priority high |

With only `CriticalRisk` + `RequiresICU` (the mock vocabulary) the module still
works: the critical patient gets any doctor and the ICU bed.

**From M1 (`EnvironmentState`)**: `available`, `assigned_patient_ids`,
`assigned_resource_ids` and `constraints` (`max_patients_per_doctor` = 2,
`max_patients_per_bed` = 1). The allocator only receives a snapshot, so the
helpers `occupants()` and `remaining_capacity()` in `problem.py` apply M1's
documented rules to the snapshot (same meaning as `Environment.occupants()`,
`available_staff()` and `available_resources()`). Requirements already met
(patient already has an ICU bed or a matching doctor) are skipped. A patient
in an emergency bed who newly requires an ICU bed remains eligible for ICU
allocation when one is available. The resulting allocation represents the
target ICU assignment; M5 plans an explicit atomic transfer so the current bed
is retained unless the ICU assignment can be made. Other bed-to-bed changes
remain blocked.

## Search problem formalisation

| Element | Definition |
|---|---|
| Requirements | `r0..r(k-1)` sorted by priority (critical, high, normal), then patient id, doctor before bed |
| State | `(i, capacities)` = next requirement to decide + remaining capacity of every doctor and bed (the decisions taken so far are kept on the path) |
| Initial state | `i = 0`, capacities from the snapshot (`available == False` gives 0) |
| Actions | `AssignDoctor(p, d)`, `ReserveICU(p, b)`, `AssignEmergencyBed(p, b)` for every compatible item with capacity left, and `Defer(ri)` |
| Transition | an assignment decrements the item's capacity; every action moves to `i + 1` |
| Goal test | `i == k`: every requirement has been decided. The allocation is fully valid when no **critical** requirement was deferred |
| Duplicate detection | two nodes with the same `(i, capacities)` have the same future, so only the cheaper one is kept |

Conflicts are impossible by construction: an item with no capacity is never
proposed. `validate_allocation()` checks the final result again.

## Cost function

| Term | Value | Objective served |
|---|---|---|
| Each assignment | 1 | use resources efficiently |
| Doctor workload | +0.5 per patient the doctor already follows | spread patients across doctors |
| Specialty mismatch | +3 (a doctor of another specialty stands in) | right specialist first |
| Defer a requirement | critical 100, high 40, normal 15 | prioritise critical patients, minimise waiting |

A deferral is always much more expensive than any assignment, so a
requirement is only deferred when no resource is left, and the least urgent
patient waits first.

## Heuristic (A*)

`h(n)` = lower bound of the cost of the undecided requirements:

1. **Beds** (per type, no substitution): with `n` requirements and `c` free
   units, `max(0, n - c)` must be deferred. Pay the cheapest deferrals, and 1
   for each other requirement.
2. **Doctors** (one pool, substitution allowed): same counting over all
   doctors. The unavoidable deferrals are taken where deferring costs the
   least extra; every other requirement pays its cheapest possible
   assignment.

This is "the number of unsatisfied requirements, weighted by criticality".
It never over-estimates (tested on 40 random cases: `h(start) <= optimal`),
so A* returns the same optimal cost as UCS.

## UCS vs A* (output of `python -m search.demo`)

| Case | Strategy | Explored | Generated | Peak queue | Cost |
|---|---|---|---|---|---|
| Initial (P1 critical, P2, P3) | UCS | 11 | 25 | 15 | 6.50 |
| | A* | 8 | 20 | 13 | 6.50 |
| 8 patients, 3 doctors, 1 ICU, 3 EB | UCS | 615 | 811 | 191 | 192.50 |
| | A* | 177 | 284 | 107 | 192.50 |
| 10 patients | UCS | 1566 | 1924 | 348 | 252.50 |
| | A* | 273 | 396 | 129 | 252.50 |

Both find the same optimal allocation. A* explores 3 to 6 times fewer states
and the gap grows with the number of patients. On tiny cases UCS can be
faster in milliseconds because computing `h` has a cost of its own.

## Integration (M6)

`AllocationService()` passes `tests/integration/test_dynamic_demo.py`
unchanged (see `tests/search/test_integration_m4.py`). In
`app/composition.py`:

```python
from search import AllocationService
...
allocator=AllocationService(),
```

`scope="all"` also gives beds and doctors to non-critical patients (project
example: ICU1 to P1, EB1 to P2, EB2 to P3). Two M6 assertions count exact plan
actions (`["A2"]`, `completed`) and would need updating. There is also no
"release/transfer" action in the shared schemas yet, so a patient placed in an
emergency bed who later becomes critical cannot be moved to the ICU by the
plan: M4 reports it as *blocked* with `NO_FEASIBLE_ALLOCATION`.

## Tests

```powershell
python -m pytest tests/search -q
python -m pytest -q
```
