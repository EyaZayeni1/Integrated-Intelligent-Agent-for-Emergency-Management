"""Optional HTTP API and same-origin static frontend server."""

from __future__ import annotations

from pathlib import Path
import site
from sysconfig import get_path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from shared.schemas.events import EnvironmentEvent

from .simulation import SimulationConflict, SimulationSession


FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if not FRONTEND_DIR.is_dir():
    installed_frontend = Path("share") / "emergency-ai-agent" / "frontend"
    candidates = (
        Path(get_path("data")) / installed_frontend,
        Path(site.USER_BASE) / installed_frontend,
    )
    FRONTEND_DIR = next(
        (path for path in candidates if path.is_dir()),
        candidates[0],
    )


class SpeedRequest(BaseModel):
    speed: float


def create_app(session: SimulationSession | None = None) -> FastAPI:
    simulation = session or SimulationSession()
    application = FastAPI(
        title="Emergency AI Agent Simulation",
        description="Educational simulation only; not a medical tool.",
        version="1.0.0",
    )
    application.state.simulation = simulation

    @application.get("/api/state")
    def get_state() -> dict[str, Any]:
        return simulation.snapshot()

    @application.post("/api/start")
    def start() -> dict[str, Any]:
        try:
            return simulation.start()
        except SimulationConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.post("/api/pause")
    def pause() -> dict[str, Any]:
        return simulation.pause()

    @application.post("/api/resume")
    def resume() -> dict[str, Any]:
        return simulation.resume()

    @application.post("/api/reset")
    def reset(scenario: str | None = Query(default=None)) -> dict[str, Any]:
        try:
            return simulation.reset(scenario)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.post("/api/speed")
    def set_speed(request: SpeedRequest) -> dict[str, Any]:
        try:
            return simulation.set_speed(request.speed)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.post("/api/step")
    def step() -> dict[str, Any]:
        try:
            return simulation.step()
        except SimulationConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.post("/api/events")
    def send_event(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            event = EnvironmentEvent.model_validate(payload)
        except ValidationError as error:
            raise HTTPException(status_code=422, detail=error.errors()) from error
        try:
            result = simulation.send_event(event)
        except (SimulationConflict, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return result

    @application.post("/api/events/random-critical-patient")
    def add_random_critical_patient() -> dict[str, Any]:
        try:
            return simulation.add_random_critical_patient()
        except (SimulationConflict, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.post("/api/events/random-patient")
    def add_random_patient() -> dict[str, Any]:
        try:
            return simulation.add_random_patient()
        except (SimulationConflict, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.post("/api/events/professor-demo-critical-patient")
    def add_professor_demo_critical_patient() -> dict[str, Any]:
        try:
            return simulation.add_professor_demo_critical_patient()
        except (SimulationConflict, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.post("/api/events/{kind}")
    def trigger_event(kind: str) -> dict[str, Any]:
        try:
            return simulation.trigger(kind)
        except (SimulationConflict, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    application.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_DIR / "assets"),
        name="frontend-assets",
    )
    return application


app = create_app()


def main() -> None:
    uvicorn.run("app.api:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
