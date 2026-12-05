"""Cost function and A* heuristic for the allocation search.

Why this cost is meaningful for the simulated emergency department
------------------------------------------------------------------
The objectives in the scenario are ``prioritize_critical``,
``avoid_resource_conflicts`` and ``minimize_waiting_time``.

* **Resource usage** (``ASSIGN_COST = 1``): each assignment uses a scarce
  resource, so among equally good allocations the search prefers the one that
  uses fewer of them.
* **Workload** (``LOAD_COST = 0.5`` per patient the doctor already follows):
  spreads patients across doctors instead of saturating one of them.
* **Specialty mismatch** (``MISMATCH_COST = 3``): a doctor of another
  specialty may stand in for the requested one, but this is penalised so the
  right specialist is always preferred when one is free.
* **Deferral / waiting** (``DEFER_COST[priority]``): leaving a requirement
  unmet means the patient keeps waiting. The penalty grows with the priority
  (critical 100, high 40, normal 15), and it is far larger than any
  assignment, so the search only defers when no resource is left, and then
  defers the least urgent patient first. This is how "prioritise critical
  patients" becomes part of the cost.

Conflicts (two patients in one bed, a doctor above capacity, an unavailable
resource) are not penalised: they are impossible, because the action
generator never proposes them.

Heuristic h(n) for A*
---------------------
For the requirements still undecided, h(n) adds three lower bounds:

1. **Beds** of each type cannot be substituted. If ``n`` requirements need a
   type and only ``c`` units are free, at least ``n - c`` must be deferred:
   the bound pays the ``n - c`` *cheapest* deferrals plus ``ASSIGN_COST`` for
   the others.
2. **Doctors** can be substituted, so they share one pool. The same counting
   gives ``max(0, n - c)`` unavoidable deferrals (chosen where deferring
   costs the least extra); every other doctor requirement pays at least
   ``ASSIGN_COST`` + the smallest workload and mismatch cost it can get.
3. Nothing else: undecided requirements never cost less than this.

Every term is a cost the remaining path must pay at least once, so h never
over-estimates (admissible): A* returns the same optimal cost as UCS while
expanding fewer states. It is "the number of unsatisfied requirements,
weighted by patient criticality", as suggested by the project statement.
"""

from __future__ import annotations

from .problem import AllocationProblem, Candidate, Priority, Requirement, RequirementKind


ASSIGN_COST = 1.0
LOAD_COST = 0.5
MISMATCH_COST = 3.0
DEFER_COST: dict[Priority, float] = {
    Priority.CRITICAL: 100.0,
    Priority.HIGH: 40.0,
    Priority.NORMAL: 15.0,
}


def specialty_matches(requirement: Requirement, candidate: Candidate) -> bool:
    if requirement.kind is RequirementKind.BED:
        return True
    return requirement.target is None or candidate.kind == requirement.target


def assign_cost(
    requirement: Requirement, candidate: Candidate, used_in_path: int
) -> float:
    """Cost of ``Assign(requirement, candidate)``.

    ``used_in_path`` = patients already given to this candidate earlier in the
    same search path (adds to the workload it already had in the snapshot).
    """
    cost = ASSIGN_COST
    if candidate.is_staff:
        cost += LOAD_COST * (candidate.current_load + used_in_path)
        if not specialty_matches(requirement, candidate):
            cost += MISMATCH_COST
    return cost


def defer_cost(requirement: Requirement) -> float:
    return DEFER_COST[requirement.priority]


def heuristic(
    problem: AllocationProblem,
    index: int,
    capacities: dict[str, int],
) -> float:
    """Admissible estimate of the cost of deciding requirements[index:]."""
    remaining = problem.requirements[index:]
    if not remaining:
        return 0.0

    total = 0.0
    # 1. Beds, per type.
    bed_groups: dict[str, list[Requirement]] = {}
    doctor_reqs: list[Requirement] = []
    for req in remaining:
        if req.kind is RequirementKind.BED:
            bed_groups.setdefault(req.target or "", []).append(req)
        else:
            doctor_reqs.append(req)

    for bed_type, reqs in bed_groups.items():
        free = sum(
            capacities.get(c.id, 0)
            for c in problem.candidates.values()
            if not c.is_staff and c.kind == bed_type
        )
        deferrals = sorted(defer_cost(r) for r in reqs)
        must_defer = max(0, len(reqs) - free)
        total += sum(deferrals[:must_defer])
        total += ASSIGN_COST * (len(reqs) - must_defer)

    # 2. Doctors, one shared pool.
    if doctor_reqs:
        doctors = [c for c in problem.candidates.values() if c.is_staff]
        free = sum(capacities.get(c.id, 0) for c in doctors)
        must_defer = max(0, len(doctor_reqs) - free)
        per_req = []
        for req in doctor_reqs:
            options = [
                ASSIGN_COST
                + LOAD_COST * c.current_load
                + (0.0 if specialty_matches(req, c) else MISMATCH_COST)
                for c in doctors
                if capacities.get(c.id, 0) > 0
            ]
            best_assign = min(options) if options else defer_cost(req)
            # Bound for this requirement whether it is served or deferred.
            per_req.append((min(best_assign, defer_cost(req)), defer_cost(req)))
        # At least must_defer requirements are deferred; the cheapest way to
        # pick them is by the smallest extra cost (deferral - cheapest
        # option). The rest pay at least their cheapest option.
        per_req.sort(key=lambda pair: pair[1] - pair[0])
        for position, (cheapest, deferral) in enumerate(per_req):
            total += deferral if position < must_defer else cheapest
    return total
