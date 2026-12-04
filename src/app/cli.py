from datetime import datetime

from shared.schemas.events import EnvironmentEvent, EnvironmentEventType
from .composition import create_demo_agent


def print_response(title: str, response) -> None:
    print(f"\n== {title} ==")
    print(f"Revision: {response.snapshot_revision}")
    print(f"Message: {response.message}")

    if response.predictions:
        print("Predictions:")
        for prediction in response.predictions:
            print(
                f"  {prediction.patient_id}: "
                f"{prediction.source.value.upper()}={prediction.risk_level.value} "
                f"({prediction.probability:.2f})"
            )

    if response.inference:
        print("Conclusions:")
        for conclusion in response.inference.conclusions:
            print(
                f"  {conclusion.predicate}("
                f"{', '.join(conclusion.arguments)})"
            )

    if response.allocation and response.allocation.allocation:
        allocation = response.allocation.allocation
        print("Allocation:")
        for assignment in allocation.assignments:
            print(
                f"  {assignment.patient_id}: "
                f"{assignment.requirement} "
                f"(doctor={assignment.staff_id}, resource={assignment.resource_id})"
            )

    if response.plan:
        print("Plan:")
        for action in response.plan.actions:
            print(f"  {action.action_id}: {action.action_type}")

    if response.execution:
        print(
            f"Execution: {response.execution.status.value}"
            f" ({response.execution.action_id or 'complete'})"
        )

    if response.errors:
        print("Errors:")
        for error in response.errors:
            print(f"  {error.code.value}: {error.message}")


def main() -> None:
    print("Integrated Emergency AI Agent - Educational Demonstration")
    agent = create_demo_agent()

    initial = agent.run_cycle()
    print_response("Initial patient P1 decision", initial)

    query = agent.reasoning.query("RequiresICU(P1)")
    print("\n== Resolution query: RequiresICU(P1) ==")
    if query.data is not None:
        print(f"Proved: {query.data.satisfied}")
        for step in query.data.trace:
            print(f"  {step.operation}: {step.details}")
    else:
        print(f"Query status: {query.status.value}")
        for error in query.errors:
            print(f"  {error.code.value}: {error.message}")

    bed_event = EnvironmentEvent(
        event_id="EVT-ICU-UNAVAILABLE",
        type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
        timestamp=datetime.now(),
        entity_id="ICU1",
        payload={"reason": "simulated_unavailable"},
        source="cli",
    )
    adapted = agent.process_event(bed_event)
    print_response("Dynamic environment - ICU1 unavailable", adapted)
    print(f"\nReplanned: {adapted.replanned}")


if __name__ == "__main__":
    main()
