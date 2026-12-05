"""Stateful application façade for the optional visual simulator."""

from __future__ import annotations

from datetime import datetime, timedelta
from random import randint, uniform
from threading import RLock
from typing import Any

from agent.controller import AgentController, AgentResponse
from environment.io import DEFAULT_SCENARIO, load_environment
from environment.state import Environment
from shared.schemas.environment import EnvironmentState
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import Patient, PhysiologicalMeasurement

from .composition import create_demo_agent


class SimulationConflict(RuntimeError):
    """The requested simulation operation is invalid in the current state."""


class SimulationSession:
    """Owns one in-memory agent session and its UI-facing journal."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._scenario_path = DEFAULT_SCENARIO
        self._agent = self._new_agent(self._scenario_path)
        self._started = False
        self._paused = False
        self._speed = 1.0
        self._last_response: AgentResponse | None = None
        self._last_execution: dict[str, Any] | None = None
        self._journal: list[dict[str, Any]] = []
        self._event_sequence = 0

    @staticmethod
    def _new_agent(scenario_path) -> AgentController:
        environment = load_environment(scenario_path)
        return create_demo_agent(environment)

    def start(self) -> dict[str, Any]:
        with self._lock:
            if not self._started:
                self._started = True
                self._paused = False
                self._record("cycle", self._agent.run_cycle())
            return self.snapshot()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._paused = True
            self._journal.append(
                {"kind": "control", "message": "Simulation paused.", "at": self._now()}
            )
            return self.snapshot()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            self._started = True
            self._paused = False
            self._journal.append(
                {"kind": "control", "message": "Simulation resumed.", "at": self._now()}
            )
            return self.snapshot()

    def reset(self, scenario: str | None = None) -> dict[str, Any]:
        with self._lock:
            if scenario in (None, "default"):
                self._agent = self._new_agent(self._scenario_path)
            elif scenario == "critical_arrival":
                state = load_environment(self._scenario_path).get_snapshot()
                state.patients = []
                self._agent = create_demo_agent(Environment(state))
            elif scenario == "professor_demo":
                state = load_environment(self._scenario_path).get_snapshot()
                patients = {patient.id: patient for patient in state.patients}
                if not {"P1", "P2"} <= patients.keys():
                    raise ValueError("The professor demo requires patients P1 and P2.")
                p1 = patients["P1"]
                if not p1.physiological_history:
                    raise ValueError("The professor demo requires P1 measurements.")
                latest_measurement = p1.physiological_history[-1]
                p1.physiological_history[-1] = latest_measurement.model_copy(
                    update={"oxygen_saturation": 88.0}
                )
                patients["P2"].symptoms = ["moderate_fever"]
                self._agent = create_demo_agent(Environment(state))
            else:
                raise ValueError(f"Unknown simulation scenario: {scenario}")
            self._started = False
            self._paused = False
            self._speed = 1.0
            self._last_response = None
            self._last_execution = None
            self._journal = []
            self._event_sequence = 0
            return self.snapshot()

    def set_speed(self, speed: float) -> dict[str, Any]:
        if not 0.25 <= speed <= 3.0:
            raise ValueError("speed must be between 0.25 and 3.0.")
        with self._lock:
            self._speed = speed
            return self.snapshot()

    def step(self) -> dict[str, Any]:
        with self._lock:
            if not self._started:
                raise SimulationConflict("Start the simulation before stepping.")
            if self._paused:
                raise SimulationConflict("Resume the simulation before stepping.")
            try:
                result = self._agent.execute_next_action()
            except RuntimeError as error:
                raise SimulationConflict(str(error)) from error
            self._last_execution = result.model_dump(mode="json")
            self._journal.append(
                {
                    "kind": "execution",
                    "execution": self._last_execution,
                    "at": self._now(),
                }
            )
            return self.snapshot()

    def send_event(self, event: EnvironmentEvent) -> dict[str, Any]:
        with self._lock:
            if not self._started:
                raise SimulationConflict("Start the simulation before sending events.")
            self._event_sequence += 1
            response = self._agent.process_event(event)
            self._record(f"event:{event.type.value}", response, event=event)
            return self.snapshot()

    def add_random_critical_patient(self) -> dict[str, Any]:
        return self._add_patient(critical=True)

    def add_random_patient(self) -> dict[str, Any]:
        return self._add_patient(critical=False)

    def add_professor_demo_critical_patient(self) -> dict[str, Any]:
        with self._lock:
            state = self._agent.environment.get_snapshot()
            if any(patient.id == "P4" for patient in state.patients):
                raise ValueError("The professor demo patient P4 has already arrived.")
            self._event_sequence += 1
            now = datetime.now()
            event = EnvironmentEvent(
                event_id=f"UI-PROFESSOR-DEMO-PATIENT-{self._event_sequence}",
                type=EnvironmentEventType.PATIENT_ADDED,
                timestamp=now,
                entity_id="P4",
                payload={
                    "age": 34,
                    "symptoms": ["chest_pain", "shortness_of_breath"],
                    "status": "waiting",
                    "physiological_history": [
                        {
                            "timestamp": now,
                            "heart_rate": 142,
                            "systolic_blood_pressure": 76,
                            "oxygen_saturation": 82.0,
                            "temperature_celsius": 39.1,
                            "respiratory_rate": 30,
                        }
                    ],
                },
                source="interface",
            )
            return self.send_event(event)

    def _add_patient(self, critical: bool) -> dict[str, Any]:
        with self._lock:
            state = self._agent.environment.get_snapshot()
            existing_ids = {
                int(patient.id[1:])
                for patient in state.patients
                if patient.id.startswith("P") and patient.id[1:].isdigit()
            }
            patient_number = max(existing_ids, default=0) + 1
            self._event_sequence += 1
            now = datetime.now()
            measurement = (
                {
                    "heart_rate": 142,
                    "systolic_blood_pressure": 76,
                    "oxygen_saturation": 82.0,
                    "temperature_celsius": 39.1,
                    "respiratory_rate": 30,
                }
                if critical
                else {
                    "heart_rate": randint(72, 98),
                    "systolic_blood_pressure": randint(110, 135),
                    "oxygen_saturation": round(uniform(95.0, 99.0), 1),
                    "temperature_celsius": round(uniform(37.5, 38.2), 1),
                    "respiratory_rate": randint(13, 20),
                }
            )
            event = EnvironmentEvent(
                event_id=f"UI-PATIENT-{self._event_sequence}",
                type=EnvironmentEventType.PATIENT_ADDED,
                timestamp=now,
                entity_id=f"P{patient_number}",
                payload={
                    "age": randint(18, 88),
                    "symptoms": (
                        ["chest_pain", "shortness_of_breath"]
                        if critical
                        else ["moderate_fever"]
                    ),
                    "status": "waiting",
                    "physiological_history": [
                        {
                            "timestamp": now,
                            **measurement,
                        }
                    ],
                },
                source="interface",
            )
            return self.send_event(event)

    def trigger(self, kind: str, entity_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            state = self._agent.environment.get_snapshot()
            now = datetime.now()
            self._event_sequence += 1
            event_id = f"UI-{kind.upper()}-{self._event_sequence}"

            if kind == "icu_unavailable":
                resource_id = entity_id or self._first_resource_id(state, "icu_bed")
                event_type = EnvironmentEventType.RESOURCE_UNAVAILABLE
                event_entity = resource_id
                payload: dict[str, Any] = {"reason": "simulated_event"}
            elif kind == "emergency_bed_unavailable":
                resource = next(
                    (
                        item
                        for item in state.resources
                        if item.type.value == "emergency_bed"
                        and item.available
                        and (entity_id is None or item.id == entity_id)
                    ),
                    None,
                )
                if resource is None:
                    raise ValueError("No available emergency bed can be marked unavailable.")
                event_type = EnvironmentEventType.RESOURCE_UNAVAILABLE
                event_entity = resource.id
                payload = {"reason": "simulated_event"}
            elif kind == "doctor_unavailable":
                staff_id = entity_id or self._first_staff_id(state, "doctor")
                event_type = EnvironmentEventType.STAFF_UNAVAILABLE
                event_entity = staff_id
                payload = {}
            elif kind == "resource_released":
                patient, resource_id = self._first_resource_assignment(state)
                event_type = EnvironmentEventType.RESOURCE_RELEASED
                event_entity = patient.id
                payload = {"patient_id": patient.id, "resource_id": resource_id}
            elif kind == "deteriorate":
                patient = self._select_patient(state, entity_id)
                latest = (
                    max(patient.physiological_history, key=lambda item: item.timestamp)
                    if patient.physiological_history
                    else None
                )
                timestamp = (
                    latest.timestamp + timedelta(minutes=15)
                    if latest is not None
                    else now
                )
                event_type = EnvironmentEventType.PATIENT_UPDATED
                event_entity = patient.id
                payload = {
                    "measurement": {
                        "timestamp": timestamp,
                        "heart_rate": min(250, (latest.heart_rate if latest else 100) + 35),
                        "systolic_blood_pressure": max(
                            40, (latest.systolic_blood_pressure if latest else 120) - 40
                        ),
                        "oxygen_saturation": max(
                            50.0, (latest.oxygen_saturation if latest else 98.0) - 14.0
                        ),
                        "temperature_celsius": min(
                            45.0, (latest.temperature_celsius if latest else 37.0) + 2.0
                        ),
                        "respiratory_rate": min(
                            60, (latest.respiratory_rate if latest and latest.respiratory_rate else 16) + 14
                        ),
                    }
                }
            else:
                raise ValueError(f"Unknown event kind: {kind}")

            event = EnvironmentEvent(
                event_id=event_id,
                type=event_type,
                timestamp=now,
                entity_id=event_entity,
                payload=payload,
                source="interface",
            )
            return self.send_event(event)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self._agent.environment.get_snapshot()
            response = self._last_response
            plan = response.plan if response is not None else None
            pending = self._agent.execution.pending_plan
            completed_count = max(
                0,
                len(plan.actions) - len(pending.actions if pending else []),
            ) if plan is not None else 0
            return {
                "started": self._started,
                "paused": self._paused,
                "speed": self._speed,
                "allocator_mode": "M4 AllocationService · scope=all",
                "environment": state.model_dump(mode="json"),
                "predictions": [
                    prediction.model_dump(mode="json")
                    for prediction in (response.predictions if response else [])
                ],
                "inference": (
                    response.inference.model_dump(mode="json")
                    if response and response.inference
                    else None
                ),
                "allocation": (
                    response.allocation.model_dump(mode="json")
                    if response and response.allocation
                    else None
                ),
                "allocation_trace": (
                    response.allocation.trace
                    if response and response.allocation
                    else []
                ),
                "plan": plan.model_dump(mode="json") if plan else None,
                "pending_actions": (
                    [action.model_dump(mode="json") for action in pending.actions]
                    if pending
                    else []
                ),
                "completed_actions": completed_count,
                "last_execution": self._last_execution,
                "response": self._response_dump(response),
                "journal": list(self._journal),
            }

    def _record(
        self,
        kind: str,
        response: AgentResponse,
        event: EnvironmentEvent | None = None,
    ) -> None:
        self._last_response = response
        entry: dict[str, Any] = {
            "kind": kind,
            "message": response.message,
            "replanned": response.replanned,
            "revision": response.snapshot_revision,
            "at": self._now(),
        }
        if event is not None:
            entry["event"] = event.model_dump(mode="json")
        if response.inference is not None:
            entry["inference_trace"] = [
                step.model_dump(mode="json") for step in response.inference.trace
            ]
        if response.allocation is not None:
            entry["allocation_trace"] = response.allocation.trace
        if response.execution is not None:
            entry["execution"] = response.execution.model_dump(mode="json")
            self._last_execution = entry["execution"]
        if response.errors:
            entry["errors"] = [
                error.model_dump(mode="json") for error in response.errors
            ]
        self._journal.append(entry)

    @staticmethod
    def _response_dump(response: AgentResponse | None) -> dict[str, Any] | None:
        if response is None:
            return None
        return {
            "snapshot_revision": response.snapshot_revision,
            "message": response.message,
            "replanned": response.replanned,
            "errors": [error.model_dump(mode="json") for error in response.errors],
        }

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat()

    @staticmethod
    def _first_resource_id(state: EnvironmentState, resource_type: str) -> str:
        resource = next(
            (item for item in state.resources if item.type.value == resource_type),
            None,
        )
        if resource is None:
            raise ValueError(f"No {resource_type.replace('_', ' ')} is configured.")
        return resource.id

    @staticmethod
    def _first_staff_id(state: EnvironmentState, role: str) -> str:
        staff = next(
            (item for item in state.staff if item.role == role and item.available),
            None,
        )
        if staff is None:
            raise ValueError(f"No available {role} can be marked unavailable.")
        return staff.id

    @staticmethod
    def _select_patient(state: EnvironmentState, patient_id: str | None) -> Patient:
        if patient_id is not None:
            patient = next(
                (patient for patient in state.patients if patient.id == patient_id),
                None,
            )
            if patient is None:
                raise ValueError(f"Unknown patient {patient_id!r}.")
            return patient
        patient = next(
            (
                patient
                for patient in state.patients
                if patient.status.value not in {"transferred", "discharged"}
            ),
            None,
        )
        if patient is None:
            raise ValueError("No active patient can be selected.")
        return patient

    @staticmethod
    def _first_resource_assignment(state: EnvironmentState) -> tuple[Patient, str]:
        for patient in state.patients:
            for resource_id in patient.assigned_resource_ids:
                return patient, resource_id
        raise ValueError("No patient currently occupies a resource.")
