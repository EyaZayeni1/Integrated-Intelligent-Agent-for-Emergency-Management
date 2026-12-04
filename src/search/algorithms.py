"""Uniform Cost Search and A* over the allocation problem.

Both strategies share one best-first engine so that the comparison is fair:
same successor order, same duplicate detection, same goal test. Only the
priority changes:

* UCS orders the frontier by ``g(n)``, the cost accumulated so far.
* A* orders it by ``f(n) = g(n) + h(n)`` with ``h`` from ``costs.heuristic``.

Duplicate detection: two nodes with the same next index and the same
remaining capacities have the same future, so only the cheaper one is kept
(a node is re-opened if a cheaper path to it is found later).
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field

from .costs import assign_cost, defer_cost, heuristic, specialty_matches
from .problem import AllocationProblem, _natural_key


DEFAULT_MAX_EXPANSIONS = 200_000

# One decision per requirement: the chosen candidate id, or None for Defer.
Choice = str | None


@dataclass
class SearchOutcome:
    strategy: str
    choices: tuple[Choice, ...] | None
    cost: float
    explored_states: int
    generated_states: int
    queue_peak_size: int
    execution_time_ms: float
    limit_reached: bool = False
    trace: list[str] = field(default_factory=list)


def successors(
    problem: AllocationProblem,
    index: int,
    caps: tuple[int, ...],
) -> list[tuple[Choice, tuple[int, ...], float, str]]:
    """Actions applicable to requirement ``index``: (choice, caps', cost, name)."""
    req = problem.requirements[index]
    ids = problem.capacity_ids
    initial = dict(problem.initial_capacities)
    result: list[tuple[Choice, tuple[int, ...], float, str]] = []

    compatible = sorted(
        problem.compatible(req),
        key=lambda c: (not specialty_matches(req, c), _natural_key(c.id)),
    )
    for candidate in compatible:
        position = ids.index(candidate.id)
        if caps[position] <= 0:
            continue
        used = initial[candidate.id] - caps[position]
        new_caps = caps[:position] + (caps[position] - 1,) + caps[position + 1 :]
        cost = assign_cost(req, candidate, used)
        if candidate.is_staff:
            name = f"AssignDoctor({req.patient_id},{candidate.id})"
        elif candidate.kind == "icu_bed":
            name = f"ReserveICU({req.patient_id},{candidate.id})"
        else:
            name = f"AssignEmergencyBed({req.patient_id},{candidate.id})"
        result.append((candidate.id, new_caps, cost, name))

    result.append((None, caps, defer_cost(req), f"Defer({req.label()})"))
    return result


def best_first_search(
    problem: AllocationProblem,
    strategy: str,
    max_expansions: int = DEFAULT_MAX_EXPANSIONS,
) -> SearchOutcome:
    """Run UCS (``strategy="ucs"``) or A* (``strategy="a_star"``)."""
    use_h = strategy == "a_star"
    start = time.perf_counter()
    ids = problem.capacity_ids
    k = len(problem.requirements)

    def h(index: int, caps: tuple[int, ...]) -> float:
        if not use_h:
            return 0.0
        return heuristic(problem, index, dict(zip(ids, caps)))

    initial_caps = tuple(cap for _, cap in problem.initial_capacities)
    counter = itertools.count()
    frontier: list[tuple[float, int, int, float, int, tuple[int, ...], tuple[Choice, ...]]] = []
    heapq.heappush(
        frontier, (h(0, initial_caps), 0, next(counter), 0.0, 0, initial_caps, ())
    )
    best_g: dict[tuple[int, tuple[int, ...]], float] = {(0, initial_caps): 0.0}
    explored = 0
    generated = 1
    peak = 1
    trace = [f"{strategy}: {k} requirement(s) to decide."]

    while frontier:
        f, _, _, g, index, caps, choices = heapq.heappop(frontier)
        if g > best_g.get((index, caps), float("inf")) + 1e-9:
            continue  # stale entry, a cheaper path was found
        explored += 1

        if index == k:  # goal test
            elapsed = (time.perf_counter() - start) * 1000
            trace.append(
                f"{strategy}: goal reached, cost={g:.2f}, explored={explored}, "
                f"generated={generated}."
            )
            return SearchOutcome(strategy, choices, g, explored, generated, peak, elapsed,
                                 trace=trace)

        if explored >= max_expansions:
            elapsed = (time.perf_counter() - start) * 1000
            trace.append(f"{strategy}: stopped after {max_expansions} expansions.")
            return SearchOutcome(strategy, None, float("inf"), explored, generated, peak,
                                 elapsed, limit_reached=True, trace=trace)

        for choice, new_caps, step_cost, name in successors(problem, index, caps):
            new_g = g + step_cost
            key = (index + 1, new_caps)
            if new_g + 1e-9 >= best_g.get(key, float("inf")):
                continue
            best_g[key] = new_g
            generated += 1
            heapq.heappush(
                frontier,
                (
                    new_g + h(index + 1, new_caps),
                    -(index + 1),
                    next(counter),
                    new_g,
                    index + 1,
                    new_caps,
                    choices + (choice,),
                ),
            )
        peak = max(peak, len(frontier))

    elapsed = (time.perf_counter() - start) * 1000
    trace.append(f"{strategy}: frontier exhausted without a goal.")
    return SearchOutcome(strategy, None, float("inf"), explored, generated, peak, elapsed,
                         trace=trace)
