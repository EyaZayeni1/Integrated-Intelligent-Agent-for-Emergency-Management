import pytest

from app.simulation import SimulationSession


def test_simulation_session_exposes_replanning_and_backend_journal() -> None:
    simulation = SimulationSession()
    initial = simulation.start()

    assert initial["started"] is True
    assert initial["allocator_mode"] == "MOCK - allocateur provisoire"
    assert initial["pending_actions"]

    changed = simulation.trigger("icu_unavailable")

    assert changed["response"]["replanned"] is True
    assert changed["response"]["message"] == "No feasible resource allocation."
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
