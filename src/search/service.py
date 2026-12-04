"""Member 4 service implementing ``shared/contracts/allocation_port.py``.

``AllocationService`` is a drop-in replacement for ``mocks.MockAllocator``:

    allocator = AllocationService()             # critical patients (default,
                                                # same scope as the mock)
    allocator = AllocationService(scope="all")  # every patient with a need
    result = allocator.allocate(snapshot, inference, strategy="a_star")

Status rules (it never raises):

* ``ok``: every critical requirement is met. Non-critical requirements may
  be deferred when resources run out; the trace says which and why.
* ``degraded``: the best allocation still leaves a critical requirement
  unmet (for example the only ICU bed is out of service). ``data`` holds the
  best partial allocation and ``errors[0].code`` is
  ``NO_FEASIBLE_ALLOCATION``, so the agent knows it must not continue the old
  plan.
* ``invalid``: unknown strategy or scope.
* ``error``: the search hit its expansion limit, or an unexpected exception.

Educational simulation only: no real medical advice.
"""

from __future__ import annotations

from shared.errors import ErrorCode, ModuleError
from shared.results import ModuleResult, ResultStatus
from shared.schemas.allocation import (
    AllocationResult,
    ResourceAllocation,
    ResourceAssignment,
    SearchStatistics,
    SearchStrategy,
)
from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import LogicalInferenceResult

from .algorithms import DEFAULT_MAX_EXPANSIONS, SearchOutcome, best_first_search
from .costs import defer_cost
from .problem import AllocationProblem, Priority, Requirement, build_problem
from .validation import validate_allocation


SCOPES = {"all", "critical"}


class AllocationService:
    def __init__(
        self,
        scope: str = "critical",
        max_expansions: int = DEFAULT_MAX_EXPANSIONS,
    ) -> None:
        self.scope = scope
        self.max_expansions = max_expansions

    # --- ResourceAllocationPort ------------------------------------------

    def allocate(
        self,
        snapshot: EnvironmentState,
        inference: LogicalInferenceResult,
        strategy: str = "a_star",
    ) -> ModuleResult[AllocationResult]:
        try:
            return self._allocate(snapshot, inference, strategy)
        except Exception as exc:  # never raise across a module boundary
            return ModuleResult(
                status=ResultStatus.ERROR,
                errors=[
                    ModuleError(
                        code=ErrorCode.INTERNAL_ERROR,
                        message=f"Allocation failed: {type(exc).__name__}: {exc}",
                    )
                ],
            )

    # --- Extras for the report and the demo --------------------------------

    def compare_strategies(
        self,
        snapshot: EnvironmentState,
        inference: LogicalInferenceResult,
    ) -> dict[str, ModuleResult[AllocationResult]]:
        """Run UCS and A* on the same input (for the comparison table)."""
        return {
            s.value: self.allocate(snapshot, inference, s.value) for s in SearchStrategy
        }

    # --- Internals -----------------------------------------------------------

    def _allocate(
        self,
        snapshot: EnvironmentState,
        inference: LogicalInferenceResult,
        strategy: str,
    ) -> ModuleResult[AllocationResult]:
        strategy_value = strategy.value if isinstance(strategy, SearchStrategy) else strategy
        try:
            search_strategy = SearchStrategy(str(strategy_value).lower())
        except ValueError:
            return _invalid(f"Unknown strategy {strategy!r}; use 'ucs' or 'a_star'.",
                            "strategy")
        if self.scope not in SCOPES:
            return _invalid(f"Unknown scope {self.scope!r}; use 'all' or 'critical'.",
                            "scope")

        problem = build_problem(snapshot, inference, scope=self.scope)
        trace = _problem_trace(problem)
        outcome = best_first_search(problem, search_strategy.value, self.max_expansions)
        trace.extend(outcome.trace)
        statistics = SearchStatistics(
            explored_states=outcome.explored_states,
            generated_states=outcome.generated_states,
            execution_time_ms=outcome.execution_time_ms,
            solution_cost=outcome.cost if outcome.choices is not None else 0.0,
            queue_peak_size=outcome.queue_peak_size,
        )

        if outcome.choices is None:
            return ModuleResult(
                status=ResultStatus.ERROR,
                data=AllocationResult(allocation=None, statistics=statistics, trace=trace),
                errors=[
                    ModuleError(
                        code=ErrorCode.INTERNAL_ERROR,
                        message="Search stopped before reaching a goal state "
                        f"(limit {self.max_expansions} expansions).",
                    )
                ],
            )

        assignments, deferred = _decode(problem, outcome)
        deferred.extend(req for req, _ in problem.blocked)
        blocked_cost = sum(defer_cost(req) for req, _ in problem.blocked)
        total_cost = outcome.cost + blocked_cost
        statistics.solution_cost = total_cost

        allocation = ResourceAllocation(
            allocation_id=f"ALLOC-{snapshot.revision}",
            state_revision=snapshot.revision,
            assignments=assignments,
            estimated_cost=total_cost,
            strategy_used=search_strategy,
            valid=True,
        )
        violations = validate_allocation(snapshot, allocation)
        if violations:
            allocation.valid = False
            trace.extend(f"Violation: {v}" for v in violations)
            return ModuleResult(
                status=ResultStatus.ERROR,
                data=AllocationResult(allocation=allocation, statistics=statistics,
                                      trace=trace),
                errors=[
                    ModuleError(code=ErrorCode.CONFLICT, message="; ".join(violations))
                ],
            )
        trace.append("Validation: every assignment respects availability and capacity.")

        for req in deferred:
            trace.append(f"Unmet: {req.label()} ({req.priority.name.lower()}).")
        unmet_critical = sorted(
            {req.patient_id for req in deferred if req.priority is Priority.CRITICAL}
        )
        data = AllocationResult(allocation=allocation, statistics=statistics, trace=trace)
        if unmet_critical:
            needs = ", ".join(
                req.label() for req in deferred if req.priority is Priority.CRITICAL
            )
            return ModuleResult(
                status=ResultStatus.DEGRADED,
                data=data,
                errors=[
                    ModuleError(
                        code=ErrorCode.NO_FEASIBLE_ALLOCATION,
                        message="No available resource satisfies the critical "
                        f"requirement(s): {needs}.",
                    )
                ],
            )
        return ModuleResult(status=ResultStatus.OK, data=data)


def _invalid(message: str, field: str) -> ModuleResult[AllocationResult]:
    return ModuleResult(
        status=ResultStatus.INVALID,
        errors=[ModuleError(code=ErrorCode.INVALID_INPUT, message=message, field=field)],
    )


def _problem_trace(problem: AllocationProblem) -> list[str]:
    trace = [f"Snapshot revision {problem.state_revision}."]
    trace.extend(problem.notes)
    trace.extend(f"Already satisfied: {line}" for line in problem.already_satisfied)
    trace.extend(f"Blocked: {req.label()}: {why}" for req, why in problem.blocked)
    free = ", ".join(f"{i}={c}" for i, c in problem.initial_capacities)
    trace.append(f"Free capacity: {free or 'none'}.")
    for position, req in enumerate(problem.requirements):
        trace.append(
            f"Requirement {position}: {req.label()} "
            f"[{req.kind.value}, priority={req.priority.name.lower()}]."
        )
    return trace


def _decode(
    problem: AllocationProblem, outcome: SearchOutcome
) -> tuple[list[ResourceAssignment], list[Requirement]]:
    assignments: list[ResourceAssignment] = []
    deferred: list[Requirement] = []
    for req, choice in zip(problem.requirements, outcome.choices or ()):
        if choice is None:
            deferred.append(req)
            continue
        candidate = problem.candidates[choice]
        assignments.append(
            ResourceAssignment(
                patient_id=req.patient_id,
                staff_id=choice if candidate.is_staff else None,
                resource_id=None if candidate.is_staff else choice,
                requirement=req.label(),
            )
        )
    return assignments, deferred
