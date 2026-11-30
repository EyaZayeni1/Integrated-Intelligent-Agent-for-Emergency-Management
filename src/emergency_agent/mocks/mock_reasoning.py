from ..shared.results import ModuleResult, ResultStatus
from ..shared.schemas.environment import EnvironmentState
from ..shared.schemas.inference import Fact, InferenceStep, LogicalInferenceResult
from ..shared.schemas.prediction import RiskPrediction
from ..shared.schemas.patient import RiskLevel


class MockReasoning:
    def rebuild(
        self,
        snapshot: EnvironmentState,
        predictions: list[RiskPrediction],
    ) -> ModuleResult[LogicalInferenceResult]:
        conclusions: list[Fact] = []
        trace: list[InferenceStep] = []

        for prediction in predictions:
            if prediction.risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL}:
                fact = Fact(
                    predicate=f"{prediction.source.value.upper()}_Risk",
                    arguments=[prediction.patient_id, prediction.risk_level.value],
                )
                step = len(trace) + 1
                trace.append(
                    InferenceStep(
                        step=step,
                        operation="prediction_fact",
                        details=f"{fact.predicate}({prediction.patient_id},{prediction.risk_level.value})",
                    )
                )

                if prediction.risk_level == RiskLevel.CRITICAL:
                    conclusions.append(
                        Fact(predicate="CriticalRisk", arguments=[prediction.patient_id])
                    )
                    trace.append(
                        InferenceStep(
                            step=len(trace) + 1,
                            operation="resolution",
                            details=f"CriticalRisk({prediction.patient_id})",
                            derived_fact=conclusions[-1],
                        )
                    )
                    conclusions.append(
                        Fact(predicate="RequiresICU", arguments=[prediction.patient_id])
                    )
                    conclusions.append(
                        Fact(
                            predicate="RequiresUrgentEvaluation",
                            arguments=[prediction.patient_id],
                        )
                    )

        result = LogicalInferenceResult(
            conclusions=conclusions,
            trace=trace,
            resolution_used=bool(trace),
            unification_used=False,
            satisfied=True,
        )
        return ModuleResult(status=ResultStatus.OK, data=result)

    def query(self, query: str) -> ModuleResult[LogicalInferenceResult]:
        return ModuleResult(
            status=ResultStatus.OK,
            data=LogicalInferenceResult(
                query=query,
                conclusions=[],
                trace=[],
                satisfied=True,
            ),
        )
