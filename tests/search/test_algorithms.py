import random

import pytest

from search.algorithms import best_first_search
from search.costs import heuristic
from search.problem import build_problem

from .helpers import bed, critical, doctor, facts, patient, snapshot, stable


def random_case(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 6)
    ids = [f"P{i}" for i in range(1, n + 1)]
    items = []
    for pid in ids:
        roll = rng.random()
        if roll < 0.3:
            items += critical(pid, rng.choice(["cardiology", "general"]))
        else:
            items += stable(pid)
            if roll < 0.5:
                items.append(f"HighRisk({pid})")
    staff = [doctor(f"D{i}", rng.choice(["general", "cardiology", "emergency"]),
                    available=rng.random() > 0.2) for i in range(1, rng.randint(1, 3) + 1)]
    beds = [bed("ICU1", "icu_bed", available=rng.random() > 0.3)]
    beds += [bed(f"EB{i}", available=rng.random() > 0.2)
             for i in range(1, rng.randint(0, 3) + 1)]
    return snapshot([patient(p) for p in ids], staff, beds), facts(*items)


@pytest.mark.parametrize("seed", range(40))
def test_a_star_finds_the_same_optimal_cost_as_ucs(seed):
    snap, inf = random_case(seed)
    problem = build_problem(snap, inf, scope="all")
    ucs = best_first_search(problem, "ucs")
    a_star = best_first_search(problem, "a_star")
    assert ucs.choices is not None and a_star.choices is not None
    assert a_star.cost == pytest.approx(ucs.cost)
    assert a_star.explored_states <= ucs.explored_states


@pytest.mark.parametrize("seed", range(40))
def test_heuristic_never_overestimates(seed):
    snap, inf = random_case(seed)
    problem = build_problem(snap, inf, scope="all")
    optimal = best_first_search(problem, "ucs").cost
    caps = dict(problem.initial_capacities)
    assert heuristic(problem, 0, caps) <= optimal + 1e-9


def test_heuristic_is_zero_at_goal():
    snap, inf = random_case(1)
    problem = build_problem(snap, inf, scope="all")
    assert heuristic(problem, len(problem.requirements),
                     dict(problem.initial_capacities)) == 0


def test_expansion_limit_stops_the_search():
    snap, inf = random_case(3)
    problem = build_problem(snap, inf, scope="all")
    outcome = best_first_search(problem, "ucs", max_expansions=1)
    if problem.requirements:
        assert outcome.limit_reached and outcome.choices is None


def test_critical_patient_gets_the_only_icu_bed_over_a_stable_one():
    snap = snapshot([patient("P1"), patient("P2")], [doctor("D1", "cardiology")],
                    [bed("ICU1", "icu_bed")])
    inf = facts("RequiresICU(P2)", *critical("P1"))  # P2 needs ICU but is not critical
    problem = build_problem(snap, inf, scope="all")
    outcome = best_first_search(problem, "a_star")
    chosen = dict(zip((r.label() for r in problem.requirements), outcome.choices))
    assert chosen["RequiresICU(P1)"] == "ICU1"
    assert chosen["RequiresICU(P2)"] is None


def test_right_specialist_is_preferred_to_a_substitute():
    snap = snapshot([patient("P1")], [doctor("D1", "general"), doctor("D2", "cardiology")],
                    [bed("ICU1", "icu_bed")])
    problem = build_problem(snap, facts(*critical("P1")))
    outcome = best_first_search(problem, "ucs")
    assert outcome.choices[0] == "D2"


def test_substitute_doctor_is_used_rather_than_leaving_patient_alone():
    snap = snapshot([patient("P1")], [doctor("D1", "general")], [bed("ICU1", "icu_bed")])
    problem = build_problem(snap, facts(*critical("P1")))
    assert best_first_search(problem, "a_star").choices == ("D1", "ICU1")
