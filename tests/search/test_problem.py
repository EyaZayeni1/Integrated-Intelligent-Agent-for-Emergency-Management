from search.problem import Priority, RequirementKind, build_problem, remaining_capacity

from .helpers import bed, critical, doctor, facts, patient, snapshot, stable, standard_hospital


def test_requirements_are_read_from_m2_conclusions_critical_first():
    snap = standard_hospital()
    inf = facts(*stable("P2"), *critical("P1"), *stable("P3"), "HighRisk(P3)")
    problem = build_problem(snap, inf, scope="all")
    labels = [r.label() for r in problem.requirements]
    assert labels == [
        "RequiresSpecialist(P1,cardiology)", "RequiresICU(P1)",
        "RequiresGeneralDoctor(P3)", "RequiresEmergencyBed(P3)",
        "RequiresGeneralDoctor(P2)", "RequiresEmergencyBed(P2)",
    ]
    assert problem.requirements[0].priority is Priority.CRITICAL
    assert problem.requirements[2].priority is Priority.HIGH
    assert problem.requirements[4].priority is Priority.NORMAL


def test_critical_scope_keeps_only_critical_patients():
    problem = build_problem(standard_hospital(), facts(*critical("P1"), *stable("P2")),
                            scope="critical")
    assert {r.patient_id for r in problem.requirements} == {"P1"}


def test_mock_vocabulary_critical_risk_and_requires_icu_only():
    problem = build_problem(standard_hospital(),
                            facts("CriticalRisk(P1)", "RequiresICU(P1)"))
    kinds = [(r.kind, r.target) for r in problem.requirements]
    assert kinds == [(RequirementKind.DOCTOR, None), (RequirementKind.BED, "icu_bed")]


def test_icu_wins_over_emergency_bed_if_both_are_derived():
    problem = build_problem(standard_hospital(),
                            facts("RequiresICU(P1)", "RequiresEmergencyBed(P1)"),
                            scope="all")
    assert [r.target for r in problem.requirements] == ["icu_bed"]
    assert any("ICU need wins" in n for n in problem.notes)


def test_unknown_and_discharged_patients_are_ignored():
    snap = snapshot([patient("P1", status="discharged")], [doctor("D1")], [bed("EB1")])
    problem = build_problem(snap, facts(*stable("P1"), *stable("P9")), scope="all")
    assert problem.requirements == []
    assert any("P9" in n for n in problem.notes)
    assert any("discharged" in n for n in problem.notes)


def test_existing_assignments_are_not_requested_again():
    snap = snapshot(
        [patient("P1", "under_treatment", staff=["D1"], resources=["ICU1"])],
        [doctor("D1", "cardiology", patients=["P1"])],
        [bed("ICU1", "icu_bed", available=False)],
    )
    problem = build_problem(snap, facts(*critical("P1")))
    assert problem.requirements == []
    assert len(problem.already_satisfied) == 2


def test_patient_in_emergency_bed_can_request_atomic_icu_upgrade():
    snap = snapshot(
        [patient("P1", "under_treatment", resources=["EB1"])],
        [doctor("D1", "cardiology")],
        [bed("ICU1", "icu_bed"), bed("EB1", available=False)],
    )
    problem = build_problem(snap, facts(*critical("P1")))
    assert problem.blocked == []
    assert [r.label() for r in problem.requirements] == [
        "RequiresSpecialist(P1,cardiology)",
        "RequiresICU(P1)",
    ]
    assert any("atomic transition from EB1" in note for note in problem.notes)


def test_remaining_capacity_follows_m1_rules():
    snap = snapshot(
        [patient("P1", "under_treatment", staff=["D1"], resources=["EB1"])],
        [doctor("D1", patients=["P1"]), doctor("D2", available=False)],
        [bed("EB1", available=False), bed("EB2"), bed("ICU1", "icu_bed", available=False)],
    )
    assert remaining_capacity(snap) == {"D1": 1, "D2": 0, "EB1": 0, "EB2": 1, "ICU1": 0}


def test_capacity_constraints_are_read_from_snapshot():
    snap = snapshot([], [doctor("D1")], [bed("EB1")],
                    constraints={"max_patients_per_doctor": 3, "max_patients_per_bed": 1})
    assert remaining_capacity(snap)["D1"] == 3
