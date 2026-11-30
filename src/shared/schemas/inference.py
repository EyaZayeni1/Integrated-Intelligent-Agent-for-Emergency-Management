from pydantic import BaseModel, Field


class Fact(BaseModel):
    predicate: str
    arguments: list[str]


class Rule(BaseModel):
    name: str
    premises: list[str]
    conclusion: str


class InferenceStep(BaseModel):
    step: int
    operation: str
    details: str
    derived_fact: Fact | None = None


class LogicalInferenceResult(BaseModel):
    query: str | None = None
    conclusions: list[Fact]
    trace: list[InferenceStep]
    resolution_used: bool = False
    unification_used: bool = False
    satisfied: bool = True
