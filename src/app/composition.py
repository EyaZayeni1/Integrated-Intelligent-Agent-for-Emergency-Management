from agent.controller import AgentController
from shared.contracts.environment_port import EnvironmentPort
from environment.io import load_environment
from mocks.mock_search import MockAllocator
from planning import PlanningService
from prediction import RiskPredictor
from reasoning.service import ReasoningService


def create_demo_agent(
    environment: EnvironmentPort | None = None,
) -> AgentController:
    return AgentController(
        environment=environment if environment is not None else load_environment(),
        reasoning=ReasoningService(),
        prediction=RiskPredictor(),
        allocator=MockAllocator(),
        planner=PlanningService(),
    )
