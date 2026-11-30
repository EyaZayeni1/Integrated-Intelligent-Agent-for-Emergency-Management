from ..agent.controller import AgentController
from ..mocks.mock_environment import MockEnvironment
from ..mocks.mock_planning import MockPlanner
from ..mocks.mock_prediction import MockRiskPredictor
from ..mocks.mock_reasoning import MockReasoning
from ..mocks.mock_search import MockAllocator


def create_demo_agent() -> AgentController:
    return AgentController(
        environment=MockEnvironment(),
        reasoning=MockReasoning(),
        prediction=MockRiskPredictor(),
        allocator=MockAllocator(),
        planner=MockPlanner(),
    )
