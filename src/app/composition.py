from agent.controller import AgentController
from environment.io import load_environment
from shared.contracts.allocation_port import ResourceAllocationPort
from shared.contracts.environment_port import EnvironmentPort
from planning import PlanningService
from prediction import RiskPredictor
from reasoning.service import ReasoningService
from search import AllocationService


def create_demo_agent(
    environment: EnvironmentPort | None = None,
    allocator: ResourceAllocationPort | None = None,
) -> AgentController:
    return AgentController(
        environment=environment if environment is not None else load_environment(),
        reasoning=ReasoningService(),
        prediction=RiskPredictor(),
        allocator=allocator if allocator is not None else AllocationService(scope="all"),
        planner=PlanningService(),
    )
