"""Structured input interface for the environment (Member 1).

Three ways to get data into the internal representation (shared schemas):

1. JSON files      - load_state / save_state / load_events / load_environment
2. Python dicts    - patient_from_input / measurement_from_input accept the
                     "friendly" form a form or a user would type
                     ("Chest pain", "spo2", "bp") and convert it.
3. Command line    - python -m environment.io <command> ...  (see main()).

All inputs go through environment.validation before they reach the state.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from shared.schemas.environment import EnvironmentState
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import Patient, PhysiologicalMeasurement

from .state import Environment
from .validation import EnvironmentValidationError, validate_measurement, validate_patient, validate_state


SCENARIO_DIR = Path(__file__).resolve().parents[2] / "data" / "scenarios"
DEFAULT_SCENARIO = SCENARIO_DIR / "hospital_scenario.json"
DYNAMIC_SCENARIO = SCENARIO_DIR / "dynamic_scenario.json"

# Friendly input names -> schema field names of PhysiologicalMeasurement.
VITAL_ALIASES = {
    "hr": "heart_rate",
    "heart_rate": "heart_rate",
    "bp": "systolic_blood_pressure",
    "systolic": "systolic_blood_pressure",
    "systolic_blood_pressure": "systolic_blood_pressure",
    "spo2": "oxygen_saturation",
    "oxygen_saturation": "oxygen_saturation",
    "temp": "temperature_celsius",
    "temperature": "temperature_celsius",
    "temperature_celsius": "temperature_celsius",
    "rr": "respiratory_rate",
    "respiratory_rate": "respiratory_rate",
    "timestamp": "timestamp",
}


# --- JSON files -------------------------------------------------------------


def load_state(path: str | Path) -> EnvironmentState:
    """Read and validate a complete EnvironmentState from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    state = EnvironmentState.model_validate(raw)
    validate_state(state)
    return state


def save_state(state: EnvironmentState, path: str | Path) -> None:
    """Write a state as indented JSON (datetimes in ISO 8601)."""
    text = json.dumps(state.model_dump(mode="json"), indent=2)
    Path(path).write_text(text + "\n", encoding="utf-8")


def load_environment(path: str | Path = DEFAULT_SCENARIO) -> Environment:
    """Build an Environment from a scenario file (default: hospital scenario)."""
    return Environment(load_state(path))


def load_events(path: str | Path = DYNAMIC_SCENARIO) -> list[EnvironmentEvent]:
    """Read the replayable event list of a dynamic scenario file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EnvironmentEvent.model_validate(item) for item in raw["events"]]


# --- Friendly dict input (form / CLI) -> schema objects ---------------------


def normalize_symptom(text: str) -> str:
    """'Chest pain' / 'chest-pain' -> 'chest_pain'."""
    return "_".join(text.strip().lower().replace("-", " ").split())


def measurement_from_input(raw: dict, default_time: datetime | None = None) -> PhysiologicalMeasurement:
    """Convert e.g. {"hr": 120, "bp": 85, "spo2": 88, "temp": 39} to a reading."""
    data = {}
    for key, value in raw.items():
        name = VITAL_ALIASES.get(key.strip().lower())
        if name is None:
            raise EnvironmentValidationError(
                f"Unknown vital {key!r}; use one of {sorted(VITAL_ALIASES)}.", key
            )
        data[name] = value
    data.setdefault("timestamp", default_time or datetime.now())
    measurement = PhysiologicalMeasurement.model_validate(data)
    validate_measurement(measurement)
    return measurement


def patient_from_input(raw: dict, default_time: datetime | None = None) -> Patient:
    """Convert a form-like dict to a Patient.

    Example: {"id": "P4", "age": 80, "symptoms": "Chest pain, shortness of breath",
              "vitals": {"hr": 140, "bp": 78, "spo2": 82, "temp": 38.6}}
    """
    symptoms = raw.get("symptoms", [])
    if isinstance(symptoms, str):
        symptoms = [s for s in symptoms.split(",") if s.strip()]
    history = [measurement_from_input(raw["vitals"], default_time)] if raw.get("vitals") else []
    patient = Patient(
        id=str(raw["id"]).strip().upper(),
        age=int(raw["age"]),
        sex=raw.get("sex"),
        symptoms=[normalize_symptom(s) for s in symptoms],
        physiological_history=history,
    )
    validate_patient(patient)
    return patient


# --- Command line -----------------------------------------------------------


def describe(env: Environment) -> str:
    """A short human-readable view of the current state."""
    state = env.get_snapshot()
    lines = [f"State {state.state_id}  revision={state.revision}  time={state.timestamp.isoformat()}"]
    lines.append("Patients:")
    for p in state.patients:
        latest = env.latest_vitals(p.id)
        vitals = (
            f"HR {latest.heart_rate}, BP {latest.systolic_blood_pressure}, "
            f"SpO2 {latest.oxygen_saturation}, T {latest.temperature_celsius}"
            f"{' (LOW BP)' if env.low_bp(p.id) else ''}"
            if latest
            else "no vitals"
        )
        links = p.assigned_staff_ids + p.assigned_resource_ids
        lines.append(
            f"  {p.id} {p.age}y {p.status.value:<15} {','.join(p.symptoms)} | {vitals}"
            f" | {len(p.physiological_history)} readings | assigned: {links or '-'}"
        )
    lines.append("Staff:")
    for s in state.staff:
        lines.append(
            f"  {s.id} {s.role} {s.specialty.value:<11} available={s.available} "
            f"patients={s.assigned_patient_ids or '-'}"
        )
    lines.append("Resources:")
    for r in state.resources:
        lines.append(
            f"  {r.id} {r.type.value:<14} available={r.available} "
            f"occupants={env.occupants(r.id) or '-'}"
        )
    return "\n".join(lines)


def _event(kind: EnvironmentEventType, entity_id: str, payload: dict | None = None) -> EnvironmentEvent:
    """Build an event typed by a user (source = "interface")."""
    now = datetime.now()
    return EnvironmentEvent(
        event_id=f"CLI-{kind.value}-{entity_id}-{now:%H%M%S%f}",
        type=kind,
        timestamp=now,
        entity_id=entity_id,
        payload=payload or {},
        source="interface",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m environment.io",
        description="Inspect or update a hospital scenario (simulation only).",
    )
    parser.add_argument("--state", default=str(DEFAULT_SCENARIO), help="scenario JSON to load")
    parser.add_argument("--out", help="save the updated state here (default: do not save)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("show", help="print the state")

    add = commands.add_parser("add-patient", help="a new patient arrives")
    add.add_argument("id")
    add.add_argument("age", type=int)
    add.add_argument("--symptoms", default="", help='e.g. "chest pain, fever"')
    add.add_argument("--vitals", help='JSON, e.g. \'{"hr":120,"bp":85,"spo2":88,"temp":39}\'')

    vitals = commands.add_parser("vitals", help="record one vital reading")
    vitals.add_argument("patient_id")
    vitals.add_argument("vitals", help='JSON, e.g. \'{"hr":120,"bp":85,"spo2":88,"temp":39}\'')

    off = commands.add_parser("resource-unavailable", help="take a resource out of service")
    off.add_argument("resource_id")

    replay = commands.add_parser("replay", help="replay the events of a dynamic scenario")
    replay.add_argument("--events", default=str(DYNAMIC_SCENARIO))

    args = parser.parse_args(argv)
    env = load_environment(args.state)

    events: list[EnvironmentEvent] = []
    if args.command == "add-patient":
        raw = {"id": args.id, "age": args.age, "symptoms": args.symptoms}
        if args.vitals:
            raw["vitals"] = json.loads(args.vitals)
        try:
            patient = patient_from_input(raw)
        except (EnvironmentValidationError, ValueError) as error:
            print(f"Rejected: {error}")
            return 1
        events.append(_event(EnvironmentEventType.PATIENT_ADDED, patient.id, patient.model_dump(mode="json")))
    elif args.command == "vitals":
        try:
            measurement = measurement_from_input(json.loads(args.vitals))
        except (EnvironmentValidationError, ValueError) as error:
            print(f"Rejected: {error}")
            return 1
        events.append(
            _event(
                EnvironmentEventType.PATIENT_UPDATED,
                args.patient_id,
                {"measurement": measurement.model_dump(mode="json")},
            )
        )
    elif args.command == "resource-unavailable":
        events.append(_event(EnvironmentEventType.RESOURCE_UNAVAILABLE, args.resource_id))
    elif args.command == "replay":
        events = load_events(args.events)
        print(describe(env))

    for event in events:
        result = env.apply_event(event)
        print(f"\n> {event.type.value} {event.entity_id}: {result.status.value}")
        for error in result.errors:
            print(f"  {error.code.value}: {error.message}")
    print("\n" + describe(env) if events else describe(env))

    if args.out:
        save_state(env.get_snapshot(), args.out)
        print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
