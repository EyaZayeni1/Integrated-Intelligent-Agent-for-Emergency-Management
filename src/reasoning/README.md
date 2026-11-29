# Member 2 - Logical Reasoning

`ReasoningService` implements `shared/contracts/reasoning_port.py`. Each
`rebuild()` creates a new knowledge base from the environment snapshot and the
current ML/DL predictions; no facts are carried over from an earlier rebuild.
Conclusions contain derived facts, not the snapshot or prediction input facts.

## Vocabulary

| Predicate | Arguments | Origin |
|---|---|---|
| `Patient` | `(patient_id)` | Environment |
| `Age` | `(patient_id, years)` | Environment |
| `HasSymptom` | `(patient_id, symptom)` | Environment |
| `PatientWaiting` | `(patient_id)` | Environment status |
| `Doctor` | `(staff_id)` | Environment role |
| `Specialty` | `(staff_id, specialty)` | Environment |
| `Bed` | `(resource_id)` | ICU/emergency bed |
| `Type` | `(resource_id, resource_type)` | Environment |
| `Available` | `(entity_id)` | Environment |
| `LowBloodPressure` | `(patient_id)` | Systolic pressure `< 90 mmHg` |
| `OxygenSaturation` | `(patient_id, percent)` | `oxygen_saturation` measurement, interpreted on a 0-100 scale |
| `Temperature` | `(patient_id, Celsius)` | `temperature_celsius` measurement |
| `ML_Risk`, `DL_Risk` | `(patient_id, level)` | Accepted predictions |
| `CriticalRisk`, `HighRisk` | `(patient_id)` | Rules |
| `RequiresICU`, `RequiresEmergencyBed` | `(patient_id)` | Rules |
| `RequiresUrgentEvaluation`, `RequiresGeneralDoctor` | `(patient_id)` | Rules |
| `RequiresSpecialist` | `(patient_id, specialty)` | Rules |

Risk levels are lowercase: `low`, `medium`, `high`, and `critical`.
The scenario's symptom spellings include `chest_pain` and
`shortness_of_breath`.

All three vital-related rules R5-R7 are enabled: `PhysiologicalMeasurement`
exposes `systolic_blood_pressure: int`, `oxygen_saturation: float`, and
`temperature_celsius: float`. R5 uses the user-approved systolic cutoff
`< 90 mmHg`; R6 compares oxygen saturation with 90; R7 compares Celsius
temperature with 39 and requires `shortness_of_breath`. A patient without
measurements does not receive these vital facts.

## Rules

Rules are stored as shared `Rule` values in `rules.py`; their ids, rationales,
and provenance are kept alongside them as immutable metadata.

| ID | Rule | Rationale | Source |
|---|---|---|---|
| R1 | `DL_Risk(?x, critical) -> CriticalRisk(?x)` | A qualifying DL critical-risk prediction establishes critical risk. | design decision |
| R2 | `ML_Risk(?x, critical) -> CriticalRisk(?x)` | A qualifying ML critical-risk prediction establishes critical risk. | design decision |
| R3 | `ML_Risk(?x, high) -> HighRisk(?x)` | A qualifying ML high-risk prediction establishes high risk. | design decision |
| R4 | `DL_Risk(?x, high) -> HighRisk(?x)` | A qualifying DL high-risk prediction establishes high risk. | design decision |
| R5 | `HasSymptom(?x, chest_pain) AND LowBloodPressure(?x) -> HighRisk(?x)` | Chest pain with low systolic pressure indicates high simulation risk. | project statement |
| R6 | `OxygenSaturation(?x, ?s) AND LessThan(?s, 90) -> HighRisk(?x)` | Oxygen saturation below the stated threshold indicates high risk. | design decision |
| R7 | `Temperature(?x, ?t) AND GreaterEq(?t, 39) AND HasSymptom(?x, shortness_of_breath) -> HighRisk(?x)` | High temperature with shortness of breath indicates high risk. | design decision |
| R8 | `HighRisk(?x) -> RequiresUrgentEvaluation(?x)` | High-risk patients require urgent evaluation in the simulation. | project statement |
| R9 | `CriticalRisk(?x) -> RequiresUrgentEvaluation(?x)` | Critical-risk patients require urgent evaluation. | design decision |
| R10 | `CriticalRisk(?x) -> RequiresICU(?x)` | Critical-risk patients require an ICU resource. | project statement |
| R11 | `PatientWaiting(?x) AND NOT CriticalRisk(?x) -> RequiresEmergencyBed(?x)` | A waiting patient without a critical-risk proof requires an emergency bed. | design decision |
| R12 | `CriticalRisk(?x) AND HasSymptom(?x, chest_pain) -> RequiresSpecialist(?x, cardiology)` | Critical-risk patients with chest pain require cardiology specialization. | design decision |
| R13 | `HighRisk(?x) AND HasSymptom(?x, chest_pain) -> RequiresSpecialist(?x, cardiology)` | High-risk patients with chest pain require cardiology specialization. | design decision |
| R14 | `PatientWaiting(?x) AND NOT RequiresSpecialist(?x, cardiology) -> RequiresGeneralDoctor(?x)` | A waiting patient without a cardiology requirement needs a general doctor. | design decision |

Critical risk is derived only from accepted critical ML/DL prediction facts;
vitals and symptoms cannot establish it. `RequiresICU` is derived only from
`CriticalRisk`.

## Rule and query grammar

Rules use the shared `Rule` model. Atoms have the form
`Predicate(arg, arg, ...)`. Positive premises are conjunctive; `NOT atom` is
allowed only in premises, never in conclusions. Variables start with `?`, for
example:

```text
HasSymptom(?x, chest_pain)
```

Queries use the same atom syntax, for example `RequiresICU(P1)` or
`RequiresICU(?x)`. Querying before the first successful `rebuild()` returns an
error result.

## Predictions and limits

The default probability thresholds are `critical: 0.8`, `high: 0.8`,
`medium: 0.0`, and `low: 0.0`; pass `probability_thresholds` to the
`ReasoningService` constructor to override them. For each `(patient_id,
source)` pair, only the prediction with the latest `generated_at` is
considered. Its level-specific threshold is applied. ML and DL predictions
remain separate; when accepted levels disagree, both facts are retained and a
conflict trace records that the higher risk level takes precedence.

Each rebuild uses only its current snapshot and accepted predictions.
De-escalation follows those inputs: a requirement disappears only when its
supporting evidence disappears. For example, lowering only DL from critical to
medium removes `CriticalRisk` and `RequiresICU`, but accepted ML-high evidence
or unchanged abnormal vitals may continue to support `HighRisk` and
`RequiresSpecialist`. Full recovery must also update those supporting inputs.

Inference uses function-free Horn clauses with stratified negation as failure.
Rules are checked at service construction: a predicate mentioned after `NOT`
must be in a strictly lower stratum, and all variables in a negative premise
must also appear in a positive premise of that rule. A negative cycle or unsafe
variable makes service calls return an invalid-input result.

Negation uses the simulation's closed-world assumption: within one complete
environment snapshot and its completed lower strata, a missing fact counts as
not provable for that decision cycle. This is appropriate for this bounded
educational simulation because each rebuild reconstructs its knowledge base
from the current snapshot and prediction inputs. It does not assert that a
missing fact is false in the real world.

`LessThan` and `GreaterEq` are numeric premise built-ins. Bound arguments are
parsed as floats; unbound or non-numeric inputs fail the premise and add a
warning to the trace. Probability values are used only for threshold
filtering, not as logical weights.

## Input handling and invariants

The latest prediction for a patient/source pair replaces earlier predictions.
Predictions for unknown patients are ignored with warning and ignored-prediction
trace entries. Duplicate patient ids and patients without
`physiological_history` generate warnings. Missing vital data never generates
a vital fact. Prediction acceptance/ignoring and cross-model conflicts include
the probability or level information in the trace.

Before returning a successful rebuild, the service checks that:

- `RequiresICU(p)` implies `CriticalRisk(p)`.
- Every `CriticalRisk(p)` has at least one accepted critical-level ML or DL
  prediction.
- Conclusions contain no duplicate facts.
- Every conclusion has an `apply_rule` trace step.
- No patient requires both ICU and an emergency bed.

The service also verifies every derived `RequiresICU`, `CriticalRisk`, and
`RequiresSpecialist` fact by resolution and includes proof steps in the trace.

## Running

Run the standalone educational demonstration:

```powershell
python -m reasoning.demo
```

Run the project test suite:

```powershell
pytest
```

The demo shows initial evidence and a proof, a failed ICU query, successful
negation as failure for P2, partial recovery (ML-high evidence and abnormal
vitals remain), and full recovery (ML/DL predictions and vitals are
normalized). Evidence-driven de-escalation means a requirement disappears
only after its supporting inputs have disappeared.

## Limits

This package uses a closed-world assumption only within a complete simulation
snapshot; missing knowledge is not a real-world claim of falsity. Probabilities
are threshold filters, not logical weights. The symbolic service has no
temporal reasoning: interpreting vital histories over time belongs to the DL
prediction module. Inference is function-free and restricted to the documented
positive-atom / stratified-NOT rule grammar.

This package is for an educational emergency-management simulation. It does
not make real medical claims or replace professional decision-making.
