from datetime import datetime

from emergency_agent.app.composition import create_demo_agent
from emergency_agent.shared.errors import ErrorCode
from emergency_agent.shared.schemas.events import EnvironmentEvent, EnvironmentEventType


def test_initial_decision_cycle() -> None:
    agent = create_demo_agent()
    response = agent.run_cycle()

    assert response.inference is not None
    assert response.allocation is not None
    assert response.plan is not None
    assert any(
        conclusion.predicate == "RequiresICU"
        for conclusion in response.inference.conclusions
    )


def test_icu_unavailable_triggers_replanning() -> None:
    agent = create_demo_agent()
    initial = agent.run_cycle()
    assert initial.plan is not None

    event = EnvironmentEvent(
        event_id="E1",
        type=EnvironmentEventType.RESOURCE_UNAVAILABLE,
        timestamp=datetime.now(),
        entity_id="ICU1",
    )
    adapted = agent.process_event(event)

    assert adapted.replanned is True
    assert adapted.plan is None
    assert adapted.errors
    assert adapted.errors[0].code == ErrorCode.NO_FEASIBLE_ALLOCATION
