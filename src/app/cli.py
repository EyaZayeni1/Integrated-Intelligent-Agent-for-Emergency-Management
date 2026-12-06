from datetime import datetime
from pathlib import Path

from environment.io import load_environment
from environment.state import Environment
from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from shared.schemas.patient import PhysiologicalMeasurement

from .composition import create_demo_agent


TRACE_PATH = Path(__file__).resolve().parents[2] / "logs" / "dynamic_scenarios.log"


def format_response(title: str, response) -> str:
    lines = [
        f"== {title} ==",
        f"Revision: {response.snapshot_revision}",
        f"Message: {response.message}",
        f"Replanned: {response.replanned}",
    ]

    if response.predictions:
        lines.append("Predictions:")
        for prediction in response.predictions:
            lines.append(
                f"  {prediction.patient_id}: "
                f"{prediction.source.value.upper()}={prediction.risk_level.value} "
                f"({prediction.probability:.2f})"
            )

    if response.inference:
        lines.append("Conclusions:")
        for conclusion in response.inference.conclusions:
            lines.append(
                f"  {conclusion.predicate}("
                f"{', '.join(conclusion.arguments)})"
            )

    if response.allocation:
        if response.allocation.allocation:
            lines.append("Allocation:")
            for assignment in response.allocation.allocation.assignments:
                lines.append(
                    f"  {assignment.patient_id}: "
                    f"{assignment.requirement} "
                    f"(doctor={assignment.staff_id}, resource={assignment.resource_id})"
                )
        if response.allocation.trace:
            lines.append("Allocation trace:")
            lines.extend(f"  {entry}" for entry in response.allocation.trace)

    if response.plan:
        lines.append("Plan:")
        for action in response.plan.actions:
            lines.append(f"  {action.action_id}: {action.action_type}")

    if response.execution:
        lines.append(
            f"Execution: {response.execution.status.value}"
            f" ({response.execution.action_id or 'complete'})"
        )

    if response.errors:
        lines.append("Errors:")
        for error in response.errors:
            lines.append(f"  {error.code.value}: {error.message}")

    return "\n".join(lines)


def _deterioration_environment() -> Environment:
    snapshot = load_environment().get_snapshot()
    patient = next(patient for patient in snapshot.patients if patient.id == "P1")
    patient.physiological_history = [
        PhysiologicalMeasurement(
            timestamp=datetime(2026, 1, 1, 9, 0),
            heart_rate=80,
            systolic_blood_pressure=120,
            oxygen_saturation=99.0,
            temperature_celsius=37.0,
        )
    ]
    return Environment(snapshot)


def run_dynamic_scenarios(trace_path: Path = TRACE_PATH) -> str:
    lines = ["Integrated Emergency AI Agent - Dynamic Demonstration"]

    bed_agent = create_demo_agent()
    initial = bed_agent.run_cycle()
    lines.append(format_response("ICU bed lost - initial decision", initial))

    query = bed_agent.reasoning.query("RequiresICU(P1)")
    lines.append("\n== Resolution query: RequiresICU(P1) ==")
    if query.data is not None:
        lines.append(f"Proved: {query.data.satisfied}")
        lines.extend(
            f"  {step.operation}: {step.details}"
            for step in query.data.trace
        )
    else:
        lines.append(f"Query status: {query.status.value}")
        lines.extend(
            f"  {error.code.value}: {error.message}"
            for error in query.errors
        )

    bed_event = EnvironmentEvent(
        event_id="EVT-ICU-UNAVAILABLE",
        type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
        timestamp=datetime(2026, 1, 1, 9, 20),
        entity_id="ICU1",
        payload={"reason": "simulated_unavailable"},
        source="interface",
    )
    lines.append(f"\nEvent: {bed_event.model_dump_json()}")
    bed_response = bed_agent.process_event(bed_event)
    lines.append(format_response("ICU bed lost - replanning", bed_response))
    lines.append(f"Replanned: {bed_response.replanned}")

    alternate_agent = create_demo_agent()
    alternate_initial = alternate_agent.run_cycle()
    lines.append(
        "\n" + format_response("Emergency bed loss - initial plan", alternate_initial)
    )
    emergency_bed_event = EnvironmentEvent(
        event_id="EVT-EB1-UNAVAILABLE",
        type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
        timestamp=datetime(2026, 1, 1, 9, 10),
        entity_id="EB1",
        payload={"reason": "simulated_unavailable"},
        source="interface",
    )
    lines.append(f"\nEvent: {emergency_bed_event.model_dump_json()}")
    alternate_response = alternate_agent.process_event(emergency_bed_event)
    lines.append(
        format_response("Emergency bed loss - successful replanning", alternate_response)
    )
    while alternate_agent.execution.pending_plan is not None:
        execution = alternate_agent.execute_next_action()
        lines.append(
            "Replanned action execution: "
            f"{execution.status.value} ({execution.action_id or 'complete'})"
        )
    for patient in alternate_agent.environment.get_snapshot().patients:
        lines.append(
            f"Final {patient.id} assignments: staff={patient.assigned_staff_ids}, "
            f"resources={patient.assigned_resource_ids}"
        )

    deterioration_agent = create_demo_agent(_deterioration_environment())
    stable = deterioration_agent.run_cycle()
    lines.append(
        "\n" + format_response("Patient deterioration - before event", stable)
    )
    while deterioration_agent.execution.pending_plan is not None:
        execution = deterioration_agent.execute_next_action()
        lines.append(
            "Initial plan continuation: "
            f"{execution.status.value} ({execution.action_id or 'complete'})"
        )

    deterioration_event = EnvironmentEvent(
        event_id="EVT-P1-WORSENS",
        type=EnvironmentEventType.PATIENT_UPDATED,
        timestamp=datetime(2026, 1, 1, 9, 30),
        entity_id="P1",
        payload={
            "measurement": {
                "timestamp": datetime(2026, 1, 1, 9, 30),
                "heart_rate": 138,
                "systolic_blood_pressure": 80,
                "oxygen_saturation": 85.0,
                "temperature_celsius": 39.3,
            }
        },
        source="interface",
    )
    lines.append(f"\nEvent: {deterioration_event.model_dump_json()}")
    deteriorated = deterioration_agent.process_event(deterioration_event)
    lines.append(format_response("Patient deterioration - replanning", deteriorated))

    if deterioration_agent.execution.pending_plan is not None:
        next_execution = deterioration_agent.execute_next_action()
        lines.append(
            "Next action execution: "
            f"{next_execution.status.value} ({next_execution.action_id or 'complete'})"
        )
        for error in next_execution.errors:
            lines.append(f"  {error.code.value}: {error.message}")

    final_patient = deterioration_agent.environment.get_snapshot().patients
    patient_p1 = next(patient for patient in final_patient if patient.id == "P1")
    lines.append(
        f"Final P1 assignments: staff={patient_p1.assigned_staff_ids}, "
        f"resources={patient_p1.assigned_resource_ids}"
    )

    trace = "\n".join(lines) + "\n"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(trace, encoding="utf-8")
    return trace


def main() -> None:
    print(run_dynamic_scenarios())
    print(f"Trace saved to: {TRACE_PATH}")


if __name__ == "__main__":
    main()
