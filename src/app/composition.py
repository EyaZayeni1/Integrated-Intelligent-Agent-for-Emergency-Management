from agent.controller import AgentController
from mocks.mock_environment import MockEnvironment
from mocks.mock_planning import MockPlanner
from mocks.mock_prediction import MockRiskPredictor
from mocks.mock_search import MockAllocator
from reasoning.service import ReasoningService


def create_demo_agent() -> AgentController:
    return AgentController(
        environment=MockEnvironment(),
        reasoning=ReasoningService(),
        prediction=MockRiskPredictor(),
        allocator=MockAllocator(),
        planner=MockPlanner(),
    )
