from pydantic import BaseModel, Field


class PlanningAction(BaseModel):
    action_id: str
    action_type: str
    patient_id: str | None = None
    staff_id: str | None = None
    resource_id: str | None = None
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)


class ActionPlan(BaseModel):
    plan_id: str
    state_revision: int
    allocation_id: str
    actions: list[PlanningAction]
    valid: bool = True
    estimated_steps: int


class ValidationResult(BaseModel):
    valid: bool
    failed_action_index: int | None = None
    unsatisfied_preconditions: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
