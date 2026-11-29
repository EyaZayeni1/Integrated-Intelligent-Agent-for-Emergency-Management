"""Public reasoning service implementing the shared ReasoningPort."""

from collections.abc import Sequence
from math import isfinite

from pydantic import ValidationError

from shared.errors import ErrorCode, ModuleError
from shared.results import ModuleResult, ResultStatus
from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact, InferenceStep, LogicalInferenceResult, Rule
from shared.schemas.prediction import RiskPrediction

from .conversion import populate_knowledge_base
from .inference import forward_chain
from .knowledge_base import KnowledgeBase
from .parser import format_atom, parse_atom
from .resolution import resolution_refutation
from .rules import PROBABILITY_THRESHOLD, build_rules
from .unification import Substitution, apply_subst, unify


class ReasoningService:
    """Rebuild and query a simulation's logical knowledge base."""

    def __init__(
        self,
        probability_threshold: float = PROBABILITY_THRESHOLD,
        rules: Sequence[Rule] | None = None,
        resolution_step_limit: int = 1000,
    ) -> None:
        if (
            not isinstance(probability_threshold, (int, float))
            or not isfinite(probability_threshold)
            or not 0.0 <= probability_threshold <= 1.0
        ):
            raise ValueError("probability_threshold must be between 0 and 1.")
        if resolution_step_limit < 1:
            raise ValueError("resolution_step_limit must be at least one.")

        self.probability_threshold = float(probability_threshold)
        self.rules = (
            [rule.model_copy(deep=True) for rule in rules]
            if rules is not None
            else build_rules()
        )
        self.resolution_step_limit = resolution_step_limit
        self._knowledge_base: KnowledgeBase | None = None

    @staticmethod
    def _error(
        status: ResultStatus,
        code: ErrorCode,
        message: str,
        field: str | None = None,
    ) -> ModuleResult[LogicalInferenceResult]:
        return ModuleResult(
            status=status,
            errors=[ModuleError(code=code, message=message, field=field)],
        )

    @staticmethod
    def _renumber(trace: list[InferenceStep]) -> list[InferenceStep]:
        return [
            InferenceStep(
                step=index,
                operation=item.operation,
                details=item.details,
                derived_fact=item.derived_fact,
            )
            for index, item in enumerate(trace, start=1)
        ]

    def rebuild(
        self,
        snapshot: EnvironmentState,
        predictions: list[RiskPrediction],
    ) -> ModuleResult[LogicalInferenceResult]:
        """Build a fresh knowledge base and derive its logical conclusions."""
        if not isinstance(snapshot, EnvironmentState):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "snapshot must be an EnvironmentState.",
                "snapshot",
            )
        if not isinstance(predictions, list) or any(
            not isinstance(prediction, RiskPrediction)
            for prediction in predictions
        ):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "predictions must be a list of RiskPrediction objects.",
                "predictions",
            )

        try:
            knowledge_base, trace = populate_knowledge_base(
                snapshot,
                predictions,
                self.probability_threshold,
            )
            trace.extend(forward_chain(knowledge_base, self.rules))

            icu_facts = knowledge_base.facts_by_predicate("RequiresICU")
            for fact in icu_facts:
                goal = format_atom(fact.predicate, fact.arguments)
                proved, resolution_trace = resolution_refutation(
                    knowledge_base,
                    self.rules,
                    goal,
                    step_limit=self.resolution_step_limit,
                )
                trace.extend(resolution_trace)
                if not proved:
                    return self._error(
                        ResultStatus.ERROR,
                        ErrorCode.INTERNAL_ERROR,
                        f"Resolution could not verify derived fact {goal}.",
                    )

            conclusions = [
                fact
                for fact in knowledge_base.to_fact_list()
                if "derived" in knowledge_base.sources_for(fact)
            ]
            result = LogicalInferenceResult(
                query=None,
                conclusions=conclusions,
                trace=self._renumber(trace),
                resolution_used=bool(icu_facts),
                unification_used=True,
                satisfied=True,
            )
        except (ValueError, TypeError, ValidationError) as error:
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                str(error),
            )

        self._knowledge_base = knowledge_base
        return ModuleResult(status=ResultStatus.OK, data=result)

    def query(self, query: str) -> ModuleResult[LogicalInferenceResult]:
        """Prove an atom against the most recently rebuilt knowledge base."""
        if self._knowledge_base is None:
            return self._error(
                ResultStatus.ERROR,
                ErrorCode.MODEL_NOT_READY,
                "Call rebuild() before querying the knowledge base.",
            )
        if not isinstance(query, str):
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                "query must be a string.",
                "query",
            )

        try:
            predicate, arguments = parse_atom(query)
            proved, trace = resolution_refutation(
                self._knowledge_base,
                self.rules,
                query,
                step_limit=self.resolution_step_limit,
            )
            matching_facts: list[Fact] = []
            unification_trace: list[InferenceStep] = []
            for fact in self._knowledge_base.facts_by_predicate(predicate):
                if len(fact.arguments) != len(arguments):
                    continue
                subst: Substitution = {}
                for pattern, value in zip(arguments, fact.arguments):
                    updated = unify(
                        apply_subst(pattern, subst),
                        value,
                        subst,
                    )
                    if updated is None:
                        break
                    subst = updated
                else:
                    matching_facts.append(fact)
                    if any(argument.startswith("?") for argument in arguments):
                        unification_trace.append(
                            InferenceStep(
                                step=0,
                                operation="unify",
                                details=(
                                    f"{format_atom(predicate, arguments)} with "
                                    f"{format_atom(fact.predicate, fact.arguments)} "
                                    f"{self._format_substitution(subst)}"
                                ),
                                derived_fact=fact,
                            )
                        )

            combined_trace = self._renumber([*trace, *unification_trace])
            result = LogicalInferenceResult(
                query=query,
                conclusions=matching_facts,
                trace=combined_trace,
                resolution_used=True,
                unification_used=True,
                satisfied=proved,
            )
        except (ValueError, TypeError, ValidationError) as error:
            return self._error(
                ResultStatus.INVALID,
                ErrorCode.INVALID_INPUT,
                str(error),
                "query",
            )

        return ModuleResult(status=ResultStatus.OK, data=result)

    @staticmethod
    def _format_substitution(subst: Substitution) -> str:
        bindings = ", ".join(
            f"{variable}: {apply_subst(value, subst)}"
            for variable, value in sorted(subst.items())
        )
        return "{" + bindings + "}"
