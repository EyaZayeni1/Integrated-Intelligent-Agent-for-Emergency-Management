# Emergency AI Agent

Educational simulation of an integrated intelligent agent for emergency-hospital
resource management. The project has no API, database, web UI, Streamlit UI,
LLM, or external generative-AI dependency.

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
requirements deferred. Transfers from an already occupied bed are not
implemented and are reported as blocked rather than simulated as successful.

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
