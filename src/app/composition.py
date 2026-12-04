from agent.controller import AgentController
from environment.io import load_environment
from mocks.mock_planning import MockPlanner
from mocks.mock_search import MockAllocator
from prediction import RiskPredictor
from reasoning.service import ReasoningService


def create_demo_agent() -> AgentController:
    return AgentController(
        environment=load_environment(),
        reasoning=ReasoningService(),
        prediction=RiskPredictor(),
        allocator=MockAllocator(),
        planner=MockPlanner(),
    )
