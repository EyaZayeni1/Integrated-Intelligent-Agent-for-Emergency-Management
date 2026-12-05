# Visual simulator

Optional, same-origin Canvas 2D interface. No JavaScript framework, package
manager, build step, database, or AI implementation is used in the frontend.
All predictions, inferences, allocation decisions, action plans, and
environment updates come from the Python backend.

From the repository root:

```powershell
python -m pip install -e ".[web]"
emergency-ai-agent-web
```

Open <http://127.0.0.1:8000>. The existing CLI remains separately available
with `emergency-ai-agent` and does not import the optional web dependencies.

The interface clearly identifies the resource allocator as provisional (M4
mock). The event controls submit `EnvironmentEvent` payloads; M1 performs
environment validation. The journal and decision bubble display backend
messages, inference traces, and execution results, not frontend-generated
decision explanations.

