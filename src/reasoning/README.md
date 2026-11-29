# Member 2 - Logical Reasoning

`ReasoningService` implements `shared/contracts/reasoning_port.py`. Each
`rebuild()` creates a new knowledge base from the environment snapshot and the
current ML/DL predictions; no facts are carried over from an earlier rebuild.
Conclusions contain derived facts, not the snapshot or prediction input facts.

## Vocabulary

Environment facts include `Patient(p)`, `Age(p, years)`,
`HasSymptom(p, symptom)`, `PatientWaiting(p)`, `Doctor(d)`,
`Specialty(d, specialty)`, `Bed(resource)`, `Type(resource, resource_type)`,
and `Available(entity)`.

Accepted predictions become `ML_Risk(p, level)` or `DL_Risk(p, level)`.
Risk levels are lowercase: `low`, `medium`, `high`, and `critical`.

The rules derive `CriticalRisk(p)`, `RequiresICU(p)`,
`RequiresUrgentEvaluation(p)`, `HighRisk(p)`, `RequiresEmergencyBed(p)`, and
`RequiresSpecialist(p, specialty)`. `RequiresICU(p)` is only derived from
`CriticalRisk(p)`.

## Rule and query grammar

Rules use the shared `Rule` model. A rule conclusion and each premise are
single atoms in the form `Predicate(arg, arg, ...)`. A rule with multiple
premises treats them as a conjunction. Variables start with `?`, for example:

```text
HasSymptom(?x, chest_pain)
```

Queries use the same atom syntax, for example `RequiresICU(P1)` or
`RequiresICU(?x)`. Querying before the first successful `rebuild()` returns an
error result.

## Predictions and limits

The default probability threshold is `0.8`; it can be set through the
`ReasoningService` constructor. For each `(patient_id, source)` pair, only the
prediction with the latest `generated_at` is considered. Its probability is
then compared with the threshold. ML and DL predictions remain separate; their
risk levels are never averaged or merged.

Inference uses function-free Horn clauses. It supports positive atoms,
conjunctions in rule premises, unification, forward chaining, backward
chaining, and resolution refutation. It does not support negation in rules or
function symbols. Probabilities are used only for threshold filtering, not as
logical weights. `LessThan` and `GreaterEq` are numeric premise built-ins;
their two grounded arguments are parsed as floats.

This package is for an educational emergency-management simulation. It does
not make real medical claims or replace professional decision-making.
