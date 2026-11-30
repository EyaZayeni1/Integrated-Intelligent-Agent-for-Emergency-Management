# Member 3 - ML and Deep Learning risk prediction

`RiskPredictor` (in `service.py`) implements `shared/contracts/prediction_port.py`
(`predict_ml`, `predict_dl`, `predict_all`) and returns shared `RiskPrediction`
objects. It is a drop-in replacement for `mocks.MockRiskPredictor`.
Educational simulation only: no real medical advice.

M3 does not store environment state, derive symbolic facts, allocate
resources or plan. It only turns patient data into risk evidence.

| File | Role |
|---|---|
| `service.py` | `RiskPredictor`: loads the models, applies the contract guarantees |
| `features.py` | Patient -> ML vector / DL sequence (same code for training and inference) |
| `dataset.py` | Seeded synthetic datasets (static for ML, temporal for DL) |
| `ml_model.py` | The 4 ML candidates and cross-validated selection |
| `gru.py` | GRU classifier in NumPy (forward, backpropagation through time, Adam) |
| `evaluation.py` | Accuracy, macro precision/recall/F1, critical recall, confusion matrix |
| `train.py` | `python -m prediction.train`: train, evaluate, write `artifacts/` |
| `demo.py` | `python -m prediction.demo`: scenario predictions, trend demo, M2 integration |
| `artifacts/` | `metadata.json`, `gru_model.npz`, `evaluation_report.md` (results) |

## Two models, two roles

| | ML (`source=ml`) | DL (`source=dl`) |
|---|---|---|
| Question | How risky is the patient **now**? | Where is the patient **heading**? |
| Input | age, symptoms (one-hot), **newest** reading: HR, systolic BP, SpO2, temperature, respiratory rate (+ missing flag) | last 8 readings: HR, systolic BP, SpO2, temperature, minutes since previous reading |
| Model | Random forest, selected among logistic regression, decision tree, random forest, k-NN by 5-fold CV macro F1 | 1-layer GRU (16 units) + softmax, written in NumPy |
| Label | early-warning-style score of the current state + noise | same kind of score, **projected 60 min** after the last reading + noise |

Proof that the DL model uses the trend (`python -m prediction.demo`, part 2):
three patients with the **same newest reading** (HR 112, SBP 100, SpO2 93,
37.8 °C). ML gives all three the same answer. The GRU says *critical* when the
series is deteriorating, *medium* when stable and *low* when improving.

Results (synthetic test sets, details in `artifacts/evaluation_report.md`):
ML macro F1 0.68, critical recall 0.83. GRU macro F1 0.66 against 0.52 for a
random forest that only sees the newest reading; the gain comes from the
deteriorating, improving and sudden trajectories.

Why NumPy for the GRU: no 500 MB PyTorch install on every team machine, and
the hand-written backward pass is verified against finite differences
(`tests/prediction/test_gru.py`).

## Contract guarantees (for M2 and M6)

- `patient_id` is always `patient.id`.
- `risk_level` is the shared `RiskLevel` (lowercase `low`/`medium`/`high`/`critical`).
- `probability` is a Python `float` in [0, 1]: the model's probability for the
  predicted level (rounded to 4 decimals). It is a model score, not a
  calibrated clinical probability.
- `generated_at` is the wall-clock time of the prediction and strictly
  increases across calls of one predictor, so "latest prediction per
  (patient, source)" is never ambiguous.
- `model_name`: `random_forest` for ML (whichever candidate wins the
  selection) and `gru_vitals` for DL; `model_version`: `1.0.0`.
- **No reading -> no prediction.** `predict_ml`/`predict_dl` raise
  `prediction.InsufficientDataError`; `predict_all` skips that prediction and
  never raises (any other model error is caught too and logged in
  `predictor.warnings`). Missing data therefore never creates an
  `ML_Risk`/`DL_Risk` fact, consistent with M2's rule 4.
- A single reading is enough (P4 in the dynamic scenario): the sequence is
  left-padded and masked, so the GRU then relies on the current values only.
- Respiratory rate is optional (null in M1's scenarios): the ML model imputes
  16/min and receives a `respiratory_rate_missing` flag; the GRU ignores it.
- Systolic BP only (no diastolic field), SpO2 on a 0-100 scale, as M1 sends.
- Unknown symptoms are counted in `symptom_count` but have no own column.

## Scenario results

| Patient | ML | DL | M2 conclusion |
|---|---|---|---|
| P1 (worsening series) | critical 0.99 | critical 1.00 | `CriticalRisk`, `RequiresICU`, `RequiresSpecialist(cardiology)` |
| P2 (stable, fever) | low 0.64 | low 0.73 | `RequiresEmergencyBed` |
| P3 (stable) | low 0.96 | low 0.99 | `RequiresEmergencyBed` |
| P4 (arrives, 1 reading) | critical 0.99 | critical 0.96 | `CriticalRisk`, `RequiresICU` |

Note: on M1's data ML already says *critical* for P1 (the statement's example
says ML *high* 0.87); P1's newest reading (SBP 84, SpO2 87, HR 132) is
extreme enough. We report what the trained model outputs rather than force
the example's numbers.

## Install, train, demo, test

```powershell
python -m pip install -e ".[test]"     # numpy and scikit-learn were added
python -m prediction.train             # optional: regenerates artifacts/ (~20 s)
python -m prediction.demo
pytest tests/prediction
```

`ml_model.joblib` is not committed (7 MB, tied to one scikit-learn version):
on first use `RiskPredictor` refits the random forest from the seed stored in
`metadata.json` (about 1 s, same model). The GRU weights are committed.

## Using it in the agent (M6)

```python
from prediction import RiskPredictor
AgentController(environment=..., reasoning=..., prediction=RiskPredictor(), ...)
```

`tests/prediction/test_integration_m1_m2.py` runs the full cycle with M1's
`Environment`, M2's `ReasoningService`, this predictor, and the search/planning
mocks, including the ICU1-unavailable replanning case.

Important: `app/composition.py` still uses `MockEnvironment`, whose P1 has no
vital readings. With `RiskPredictor` and that mock, P1 gets no prediction (by
design: no data, no fact), so `RequiresICU` is not derived and
`tests/integration/test_dynamic_demo.py` would fail. Swap the predictor
together with M1's `Environment` (as above), not alone.

## Limitations

See the end of `artifacts/evaluation_report.md`: synthetic data and labels
designed by the team, deliberate label noise, class imbalance handled by class
weights, uncalibrated probabilities, no trend information for single readings.
