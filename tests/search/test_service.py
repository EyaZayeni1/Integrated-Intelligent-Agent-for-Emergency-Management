from shared.errors import ErrorCode
from shared.results import ResultStatus
from shared.schemas.allocation import ResourceAllocation, ResourceAssignment, SearchStrategy

from search import AllocationService, validate_allocation

from .helpers import bed, critical, doctor, facts, patient, snapshot, stable, standard_hospital


def assignments(result):
    return [(a.patient_id, a.staff_id or a.resource_id)
            for a in result.data.allocation.assignments]


def test_project_example_icu_to_p1_emergency_beds_to_p2_and_p3():
    result = AllocationService(scope="all").allocate(
        standard_hospital(), facts(*critical("P1"), *stable("P2"), *stable("P3")))
    assert result.status is ResultStatus.OK
    assert assignments(result) == [
        ("P1", "D1"), ("P1", "ICU1"),
        ("P2", "D2"), ("P2", "EB1"),
        ("P3", "D2"), ("P3", "EB2"),
    ]
    allocation = result.data.allocation
    assert allocation.allocation_id == "ALLOC-1"
    assert allocation.state_revision == 1
    assert allocation.strategy_used is SearchStrategy.A_STAR
    assert allocation.valid
    assert result.data.statistics.solution_cost == allocation.estimated_cost


def test_default_scope_matches_mock_allocator():
    result = AllocationService().allocate(
        standard_hospital(), facts(*critical("P1"), *stable("P2"), *stable("P3")))
    assert assignments(result) == [("P1", "D1"), ("P1", "ICU1")]


def test_both_strategies_return_same_allocation_cost():
    service = AllocationService(scope="all")
    snap = standard_hospital(["P4"])
    inf = facts(*critical("P1"), *critical("P4"), *stable("P2"), *stable("P3"))
    results = service.compare_strategies(snap, inf)
    assert set(results) == {"ucs", "a_star"}
    assert results["ucs"].data.statistics.solution_cost == \
        results["a_star"].data.statistics.solution_cost
    assert results["a_star"].data.statistics.explored_states <= \
        results["ucs"].data.statistics.explored_states


def test_icu_out_of_service_gives_no_feasible_allocation():
    snap = standard_hospital()
    snap.resources[0].available = False
    result = AllocationService().allocate(snap, facts(*critical("P1")), "ucs")
    assert result.status is ResultStatus.DEGRADED
    assert result.errors[0].code is ErrorCode.NO_FEASIBLE_ALLOCATION
    assert "RequiresICU(P1)" in result.errors[0].message
    # The best partial allocation is still reported: P1 keeps a cardiologist.
    assert assignments(result) == [("P1", "D1")]


def test_two_critical_patients_one_icu_bed():
    result = AllocationService().allocate(
        standard_hospital(["P4"]), facts(*critical("P1"), *critical("P4")))
    assert result.status is ResultStatus.DEGRADED
    icu_owner = [p for p, x in assignments(result) if x == "ICU1"]
    assert icu_owner == ["P1"]
    assert "RequiresICU(P4)" in result.errors[0].message


def test_critical_requirement_can_upgrade_assigned_emergency_bed_to_icu():
    snap = snapshot(
        [patient("P1", status="under_treatment", staff=("D2",), resources=("EB1",))],
        [doctor("D1", "cardiology"), doctor("D2", patients=("P1",))],
        [bed("ICU1", "icu_bed"), bed("EB1", available=False)],
    )
    result = AllocationService(scope="all").allocate(
        snap, facts(*critical("P1"))
    )

    assert result.status is ResultStatus.OK
    allocation = result.data.allocation
    assert allocation.valid is True
    assert assignments(result) == [("P1", "D1"), ("P1", "ICU1")]
    assert not any("Blocked: RequiresICU(P1)" in line for line in result.data.trace)
    assert validate_allocation(snap, allocation) == []


def test_non_critical_shortage_is_ok_and_traced():
    snap = snapshot([patient("P1"), patient("P2")], [doctor("D1")], [bed("EB1")])
    result = AllocationService(scope="all").allocate(snap, facts(*stable("P1"),
                                                                 *stable("P2")))
    assert result.status is ResultStatus.OK
    assert any(line.startswith("Unmet: RequiresEmergencyBed(P2)")
               for line in result.data.trace)


def test_doctor_capacity_and_availability_are_respected():
    snap = snapshot([patient(f"P{i}") for i in range(1, 5)],
                    [doctor("D1"), doctor("D2", available=False)],
                    [bed(f"EB{i}") for i in range(1, 5)])
    inf = facts(*[f"RequiresGeneralDoctor(P{i})" for i in range(1, 5)])
    result = AllocationService(scope="all").allocate(snap, inf)
    doctors = [x for _, x in assignments(result)]
    assert doctors == ["D1", "D1"]  # max_patients_per_doctor = 2, D2 unavailable


def test_no_requirement_gives_empty_ok_allocation():
    result = AllocationService().allocate(standard_hospital(), facts())
    assert result.status is ResultStatus.OK
    assert result.data.allocation.assignments == []


def test_unknown_strategy_is_invalid_input():
    result = AllocationService().allocate(standard_hospital(), facts(), "dfs")
    assert result.status is ResultStatus.INVALID
    assert result.errors[0].code is ErrorCode.INVALID_INPUT


def test_strategy_enum_is_accepted():
    result = AllocationService().allocate(standard_hospital(), facts(*critical("P1")),
                                          SearchStrategy.UCS)
    assert result.data.allocation.strategy_used is SearchStrategy.UCS


def test_never_raises_on_bad_input():
    result = AllocationService().allocate(None, None)  # type: ignore[arg-type]
    assert result.status is ResultStatus.ERROR
    assert result.errors[0].code is ErrorCode.INTERNAL_ERROR


def test_validate_allocation_finds_conflicts():
    snap = snapshot([patient("P1"), patient("P2")], [doctor("D1", available=False)],
                    [bed("EB1")], revision=5)
    allocation = ResourceAllocation(
        allocation_id="X", state_revision=4, strategy_used=SearchStrategy.UCS,
        estimated_cost=0,
        assignments=[
            ResourceAssignment(patient_id="P1", resource_id="EB1", requirement="r"),
            ResourceAssignment(patient_id="P2", resource_id="EB1", requirement="r"),
            ResourceAssignment(patient_id="P2", staff_id="D1", requirement="r"),
        ],
    )
    problems = " | ".join(validate_allocation(snap, allocation))
    assert "Stale allocation" in problems
    assert "EB1 is unavailable or already occupied" in problems
    assert "D1 is unavailable" in problems
