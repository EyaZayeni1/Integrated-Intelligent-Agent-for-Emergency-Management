import pytest

from app.simulation import SimulationSession


def test_simulation_session_exposes_replanning_and_backend_journal() -> None:
    simulation = SimulationSession()
    initial = simulation.start()

    assert initial["started"] is True
    assert initial["allocator_mode"] == "M4 AllocationService · scope=all"
    assert initial["pending_actions"]
    assignments = {
        (item["patient_id"], item["resource_id"] or item["staff_id"])
        for item in initial["allocation"]["allocation"]["assignments"]
    }
    assert {("P2", "EB1"), ("P3", "EB2")} <= assignments
    assert initial["allocation_trace"]

    changed = simulation.trigger("icu_unavailable")

    assert changed["response"]["replanned"] is True
    assert "unmet critical requirements" in changed["response"]["message"]
    assert changed["plan"] is not None
    assert changed["pending_actions"]
    assert changed["environment"]["resources"][0]["available"] is False
    assert changed["journal"][-1]["event"]["type"] == "resource_unavailable"
    assert changed["journal"][-1]["errors"]


def test_simulation_controls_validate_speed_and_report_missing_patient() -> None:
    simulation = SimulationSession()

    with pytest.raises(ValueError, match="between 0.25 and 3.0"):
        simulation.set_speed(4.0)

    simulation.start()
    with pytest.raises(ValueError, match="Unknown patient"):
        simulation.trigger("deteriorate", entity_id="missing")


def test_emergency_bed_unavailable_event_replans_with_remaining_bed() -> None:
    simulation = SimulationSession()
    initial = simulation.start()
    assert initial["pending_actions"]

    changed = simulation.trigger("emergency_bed_unavailable")

    assert changed["response"]["replanned"] is True
    assert changed["response"]["message"] == "Decision cycle completed."
    assert next(
        resource
        for resource in changed["environment"]["resources"]
        if resource["id"] == "EB1"
    )["available"] is False
    assigned = {
        (item["patient_id"], item["resource_id"])
        for item in changed["allocation"]["allocation"]["assignments"]
        if item["resource_id"]
    }
    assert ("P2", "EB2") in assigned
    assert any(
        line == "Unmet: RequiresEmergencyBed(P3) (normal)."
        for line in changed["allocation_trace"]
    )
    assert changed["pending_actions"]


def test_critical_arrival_icu_interruption_scenario() -> None:
    simulation = SimulationSession()
    simulation.reset("critical_arrival")
    simulation.start()

    arrival = simulation.add_random_critical_patient()
    patient = next(
        patient
        for patient in arrival["environment"]["patients"]
        if patient["id"] == "P1"
    )
    assert patient["assigned_staff_ids"]
    assert arrival["pending_actions"]

    reservation = simulation.step()
    patient = next(
        patient
        for patient in reservation["environment"]["patients"]
        if patient["id"] == "P1"
    )
    assert patient["assigned_resource_ids"]

    interrupted = simulation.trigger("icu_unavailable")
    assert interrupted["response"]["replanned"] is True
    assert interrupted["journal"][-1]["event"]["type"] == "resource_unavailable"


def test_http_critical_arrival_keeps_best_feasible_icu_assignment() -> None:
    fastapi = pytest.importorskip("fastapi")
    test_client = pytest.importorskip("fastapi.testclient")
    del fastapi

    from app.api import create_app

    client = test_client.TestClient(create_app())
    assert client.post("/api/start").status_code == 200
    response = client.post("/api/events/random-critical-patient")
    assert response.status_code == 200
    result = response.json()

    assert result["response"]["replanned"] is True
    assert result["response"]["message"] == (
        "Decision cycle completed with unmet critical requirements."
    )
    assert result["plan"] is not None
    assert result["response"]["errors"][0]["code"] == "NO_FEASIBLE_ALLOCATION"
    assert result["allocation"]["allocation"]["valid"] is True
    assignments = result["allocation"]["allocation"]["assignments"]
    assert any(
        assignment["patient_id"] == "P1"
        and assignment["resource_id"] == "ICU1"
        for assignment in assignments
    )
    assert not any(
        assignment["patient_id"] == "P4"
        and assignment["resource_id"] == "ICU1"
        for assignment in assignments
    )
    planned_icu_assignments = [
        action
        for action in result["plan"]["actions"]
        if action["resource_id"] == "ICU1"
    ]
    assert len(planned_icu_assignments) == 1
    assert planned_icu_assignments[0]["patient_id"] == "P1"
    assert not any(
        action["resource_id"] == "ICU1" and action["patient_id"] == "P4"
        for action in result["plan"]["actions"]
    )
    patients = {patient["id"]: patient for patient in result["environment"]["patients"]}
    assert patients["P1"]["assigned_resource_ids"] == ["ICU1"]
    assert patients["P4"]["assigned_resource_ids"] == []
    assert next(
        resource
        for resource in result["environment"]["resources"]
        if resource["id"] == "ICU1"
    )["available"] is False
    assert any(
        line == "Unmet: RequiresICU(P4) (critical)."
        for line in result["allocation_trace"]
    )
    frontend = client.get("/assets/app.js").text
    assert "Avertissement · Allocation partielle" in frontend
    assert "NO_FEASIBLE_ALLOCATION" in frontend
    assert "!validPartialAllocation" in frontend


def test_optional_http_api_serves_ui_and_validates_events() -> None:
    fastapi = pytest.importorskip("fastapi")
    test_client = pytest.importorskip("fastapi.testclient")
    del fastapi

    from app.api import create_app

    client = test_client.TestClient(create_app())
    page = client.get("/")
    assert page.status_code == 200
    assert "Urgences" in page.text
    assert client.get("/assets/app.js").status_code == 200

    invalid = client.post("/api/events", json={"type": "not-an-event"})
    assert invalid.status_code == 422

    started = client.post("/api/start")
    assert started.status_code == 200
    assert started.json()["started"] is True

    random_patient = client.post("/api/events/random-patient")
    assert random_patient.status_code == 200
    assert len(random_patient.json()["environment"]["patients"]) == 4

    interruption = client.post("/api/events/icu_unavailable")
    assert interruption.status_code == 200
    assert interruption.json()["response"]["replanned"] is True
    assert next(
        resource
        for resource in interruption.json()["environment"]["resources"]
        if resource["id"] == "ICU1"
    )["available"] is False


def test_professor_demo_runs_baseline_and_replans_for_critical_arrival() -> None:
    pytest.importorskip("fastapi")
    test_client = pytest.importorskip("fastapi.testclient")

    from app.api import create_app

    client = test_client.TestClient(create_app())
    reset = client.post("/api/reset?scenario=professor_demo")
    assert reset.status_code == 200
    patients = {patient["id"]: patient for patient in reset.json()["environment"]["patients"]}
    assert patients["P1"]["age"] == 72
    assert patients["P1"]["physiological_history"][-1]["oxygen_saturation"] == 88.0
    assert patients["P2"]["age"] == 45
    assert patients["P2"]["symptoms"] == ["moderate_fever"]
    assert patients["P3"]["age"] == 30

    started = client.post("/api/start")
    assert started.status_code == 200
    baseline = started.json()
    p1_predictions = [
        prediction
        for prediction in baseline["predictions"]
        if prediction["patient_id"] == "P1"
    ]
    assert {prediction["source"] for prediction in p1_predictions} == {"ml", "dl"}
    assert all(prediction["risk_level"] == "critical" for prediction in p1_predictions)
    assert all(0 <= prediction["probability"] <= 1 for prediction in p1_predictions)
    assert any(
        fact["predicate"] == "RequiresICU" and fact["arguments"] == ["P1"]
        for fact in baseline["inference"]["conclusions"]
    )
    initial_assignments = {
        (assignment["patient_id"], assignment["resource_id"])
        for assignment in baseline["allocation"]["allocation"]["assignments"]
        if assignment["resource_id"]
    }
    assert {("P1", "ICU1"), ("P2", "EB1"), ("P3", "EB2")} <= initial_assignments

    for _ in range(20):
        if not baseline["pending_actions"]:
            break
        response = client.post("/api/step")
        assert response.status_code == 200
        baseline = response.json()
    else:
        pytest.fail("The baseline action plan did not finish.")

    outage = client.post("/api/events/icu_unavailable")
    assert outage.status_code == 200
    outage_result = outage.json()
    assert outage_result["response"]["replanned"] is True
    assert outage_result["plan"] is not None
    assert outage_result["plan"]["valid"] is True

    arrival = client.post("/api/events/professor-demo-critical-patient")
    assert arrival.status_code == 200
    result = arrival.json()
    assert result["response"]["replanned"] is True
    assert result["plan"] is not None and result["plan"]["valid"] is True
    assert result["allocation"]["allocation"]["valid"] is True
    assert any(
        prediction["patient_id"] == "P4"
        and prediction["risk_level"] == "critical"
        for prediction in result["predictions"]
    )
    assert any(
        fact["predicate"] == "RequiresICU" and fact["arguments"] == ["P4"]
        for fact in result["inference"]["conclusions"]
    )
    assert any(line == "Unmet: RequiresICU(P4) (critical)." for line in result["allocation_trace"])

    final_patients = {
        patient["id"]: patient for patient in result["environment"]["patients"]
    }
    assert final_patients["P1"]["assigned_resource_ids"] == ["ICU1"]
    assert final_patients["P2"]["assigned_resource_ids"] == ["EB1"]
    assert final_patients["P3"]["assigned_resource_ids"] == ["EB2"]
    assert final_patients["P4"]["assigned_resource_ids"] == []
    assert next(
        resource
        for resource in result["environment"]["resources"]
        if resource["id"] == "ICU1"
    )["available"] is False
    assert not any(
        action["patient_id"] == "P4" and action["resource_id"] == "ICU1"
        for action in result["plan"]["actions"]
    )
    page = client.get("/")
    assert "Exemple end-to-end" in page.text
    assert "probabilités affichées viennent des modèles" in page.text
    script = client.get("/assets/app.js").text
    assert "professorDemoCriticalPatient" in script
    assert "ATTENTE ICU" in script
