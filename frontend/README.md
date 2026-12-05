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

The interface identifies M4's real `AllocationService` and its `scope=all`
configuration. M4 considers all inferred patient needs; limited staff or beds
can still leave requirements unmet, which is shown in its allocation trace.
The event controls submit `EnvironmentEvent` payloads; M1 performs environment
validation. The journal and trace panels display backend messages, reasoning
and allocation traces, and execution results, not frontend-generated decisions.
When the backend executes `ReserveICUBed` or `AssignEmergencyBed`, the patient
walks to that assigned bed while the bed highlights; the animation represents
the actual assignment action and does not add a separate transfer step.

Use **Démo complète du sujet** for a guided end-to-end presentation. It loads
the three-patient example (P1's latest oxygen saturation is 88%), executes the
backend plan, marks ICU1 unavailable, then adds a deterministic critical P4
through an environment event. P4's arrival triggers M6's prediction, reasoning,
M4 allocation, M5 planning, and validation cycle. Existing assignments are
preserved and the unmet ICU requirement is displayed as a partial-allocation
warning. The ML/DL probabilities shown are actual model outputs, not the
illustrative values in the assignment.

To demonstrate a successful replan in the UI, start the simulation and trigger
“Lit d’urgence indisponible” before the current plan finishes. M6 cancels the
stale plan and reruns prediction, reasoning, M4 search and M5 planning. If EB2
is still free, the backend reallocates P2 to EB2 and reports P3's unmet
non-critical bed requirement rather than claiming that every patient was served.

To demonstrate a critical arrival, click “Démarrer” and then “Patient critique”.
If P1's ICU reservation is still pending, the valid partial allocation reserves
ICU1 for P1 and leaves P4 waiting. The interface shows P1 occupying ICU1 and
reports P4's unmet ICU requirement as a warning, not as a plan-invalid error.
If P1 already occupies ICU1, it remains assigned; the agent does not preempt it.
The backend still runs and validates M5 planning. If no feasible actions remain,
the valid empty plan is retained and “Aucune action en attente” does not mean
that the plan was invalidated.
