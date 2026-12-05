# Emergency AI Agent

Educational simulation of an integrated intelligent agent for emergency-hospital
resource management. The CLI works independently. An optional local HTTP API
and Canvas-based visual simulation are available; no database, Streamlit, LLM,
or external generative-AI dependency is used.

## Install

```powershell
python -m pip install -e ".[test]"
```

## Run the demo

```powershell
emergency-ai-agent
```

or:

```powershell
python -m app.cli
```

The demo uses M4's `AllocationService(scope="all")` to consider every
patient with an inferred need. Limited beds can still leave non-critical
requirements deferred. A transfer from an occupied emergency bed to ICU is
planned only after the ICU assignment is feasible and is executed atomically.

## Member 6 integration and replanning

`src/agent/` coordinates M1-M5 without reimplementing their algorithms:
it obtains the environment snapshot, reuses M3 predictions while a patient's
clinical inputs are unchanged, asks M2 to rebuild its conclusions, sends the
requirements to M4, then asks M5 to generate and validate a plan. Environment
events are applied through M1. If an event affects the requirements, available
capacity, allocation, or pending action preconditions, M6 cancels the obsolete
pending actions and starts a fresh decision cycle. If a change is unrelated and
M5 confirms the remaining plan is still valid, M6 preserves it.

For example, after P1's `ReserveICUBed` action has executed, add a new critical
patient P4. M6 reruns prediction, reasoning, allocation, and planning against
the updated environment. M4 sees that ICU1 is already occupied; M6 reports the
unsatisfied critical requirement and does not move P1 or invent a transfer.
This behavior is covered by
`test_critical_arrival_after_icu_reservation_replans_without_preemption` in
`tests/integration/test_dynamic_demo.py`. A separate test verifies that making
an unused examination room unavailable does not trigger a needless decision
cycle or discard a still-valid pending plan.

## Optional visual simulation

Install the optional web dependencies and start the local server:

```powershell
python -m pip install -e ".[web]"
emergency-ai-agent-web
```

Open <http://127.0.0.1:8000>. The UI is educational only and not a medical
tool. It displays the backend's decisions and identifies M4's
`AllocationService(scope="all")`. The web/API dependencies are not needed for
the CLI or the normal test suite. See
[`frontend/README.md`](frontend/README.md) for notes.

Use **Démo complète du sujet** to run the guided three-patient example. It
uses the real ML/DL predictions, executes the initial M4/M5 plan, marks ICU1
unavailable, then introduces critical P4 and shows M6's replanning and unmet
ICU requirement. The assignment's example probabilities are illustrative;
the interface displays the values calculated by the project's models.

## Tests

```powershell
pytest
```

## Parallel development

Members 1-5 implement their assigned package independently:

1. `environment/`
2. `reasoning/`
3. `prediction/`
4. `search/`
5. `planning/`

During integration they implement only the interfaces in
`shared/contracts/`. Shared domain types are under `shared/schemas/`.
Temporary implementations used by the demo belong in `mocks/`.
