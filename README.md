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
requirements deferred. Transfers from an already occupied bed are not
implemented and are reported as blocked rather than simulated as successful.
## Optional visual simulation

Install the optional web dependencies and start the local server:

```powershell
python -m pip install -e ".[web]"
emergency-ai-agent-web
```

Open <http://127.0.0.1:8000>. The UI is educational only and not a medical
tool. It displays the backend's decisions and labels the M4 resource allocator
as provisional (mock). The web/API dependencies are not needed for the CLI or
the normal test suite. See [`frontend/README.md`](frontend/README.md) for notes.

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
