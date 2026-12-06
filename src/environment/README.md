# Member 1 - Environment and Knowledge Representation

Represents the simulated emergency department: patients, medical staff,
beds/equipment, assignments, and how all of these change over time.
Educational simulation only: no real medical advice.

`Environment` (in `state.py`) implements `shared/contracts/environment_port.py`
(`get_snapshot`, `apply_event`, `list_patients`), so it is a drop-in
replacement for `mocks.MockEnvironment`.

| File | Role |
|---|---|
| `state.py` | `Environment`: holds the state, queries, updates, `apply_event` |
| `validation.py` | Vocabularies, ranges, id conventions, link/capacity checks |
| `io.py` | JSON load/save, friendly form/CLI input, command line |
| `data/scenarios/hospital_scenario.json` | Complete initial state (P1-P3, D1-D2, ICU1, EB1-EB2) |
| `data/scenarios/dynamic_scenario.json` | Replayable events: P4 arrives, ICU1 out of service, P1 worsens |

`data/scenarios/initial_scenario.json` is left unchanged because Member 2's
tests depend on it containing only P1 without vitals.

## Knowledge-representation model

All entities use the shared schemas (`shared/schemas/`); M1 adds no field.

| Entity | Attributes | Example |
|---|---|---|
| Patient | id, age, sex, symptoms, physiological_history, status, assigned_staff_ids, assigned_resource_ids | P1, 72, [chest_pain, shortness_of_breath] |
| PhysiologicalMeasurement | timestamp, heart_rate, systolic_blood_pressure, oxygen_saturation (0-100), temperature_celsius, respiratory_rate? | 09:00, 132, 84, 87.0, 39.0 |
| MedicalStaff | id, name, role, specialty, available, assigned_patient_ids | D1, doctor, cardiology |
| HospitalResource | id, type, available | ICU1, icu_bed |
| EnvironmentState | state_id, revision, timestamp, patients, staff, resources, objectives, constraints | revision 1 |

**Relations**
- patient <-> staff: stored on both sides (`Patient.assigned_staff_ids` and
  `MedicalStaff.assigned_patient_ids`). Every update keeps them consistent.
- patient -> resource: stored on the patient (`Patient.assigned_resource_ids`).
  A resource's occupants are derived (`env.occupants("ICU1")`).
- "busy" staff = follows at least one patient (`env.is_busy("D1")`).
- A patient occupies at most one bed.

**Derived knowledge (not stored)**
- `low_bp(p)`: newest systolic BP < 90 mmHg (`LOW_SYSTOLIC_BP_THRESHOLD`,
  mirrors M2's `LOW_SYSTOLIC_PRESSURE_THRESHOLD`, rule R5).
- Priorities and requirements (`RequiresICU`, ...) come from M2's conclusions,
  never from M1.

**Vocabulary (validated in `validation.py`)**
- Symptoms: lowercase snake_case from `chest_pain`, `shortness_of_breath`,
  `abdominal_pain`, `fever`, `moderate_fever` (the strings M2's rules/demo use).
- Roles: `doctor`, `nurse`. Specialties: `general`, `cardiology`, `emergency`, `icu`.
- Resource types: `icu_bed`, `emergency_bed`, `examination_room`, `ventilator`.
- Ids: patients `P1..`, doctors `D1..`, nurses `N1..`, ICU beds `ICU1..`,
  emergency beds `EB1..`.
- Ranges: age 0-120, heart rate 20-250, systolic 40-260, SpO2 50-100,
  temperature 30-45 °C, respiratory rate 4-60 (optional).
- Every reading has heart rate, systolic BP, SpO2 and temperature.

## State, availability and constraints

- `available` = "can be allocated right now". It is `False` if the entity is
  **full** (bed occupied, doctor at capacity) **or out of service**
  (`set_*_available(id, False)`). Releasing a patient from an out-of-service
  bed does not make it available again; only `set_resource_available(id, True)` does.
- Capacities come from `constraints` (defaults in brackets):
  `max_patients_per_doctor` [2], `max_patients_per_bed` [1]. Nurses have no
  limit; other equipment holds one patient.
- Objectives in the scenario: `prioritize_critical`, `avoid_resource_conflicts`,
  `minimize_waiting_time` (labels for M4/M5; M1 does not interpret them).

## Patient lifecycle

```
waiting --assign--> under_treatment --> transferred | discharged (final)
   ^                      |
   +--- last assignment released (agent must replan)
```

- `assign()` moves a waiting patient to `under_treatment`.
- When the last staff/resource is released, an `under_treatment` patient goes
  back to `waiting` (M2 then derives `PatientWaiting` again).
- `transferred` / `discharged` free every staff member and resource.
- M5's "in_treatment" = `under_treatment`; "assigned" = non-empty assignment lists.

## Revisions and timestamps

Every successful update increments `revision` by exactly one and sets
`timestamp` (the event's timestamp for `apply_event`, otherwise now).
A rejected update changes nothing. A plan/allocation whose `state_revision`
differs from the snapshot's `revision` is stale.
Timestamps are naive datetimes, ISO 8601 in JSON (`2026-01-01T09:00:00`).

## Queries

```python
from environment.io import load_environment
env = load_environment()                 # data/scenarios/hospital_scenario.json
env.get_snapshot()                       # full copy, whole vitals history (for M3)
env.snapshot_latest_vitals()             # copy with only the newest reading (for M2)
env.get_patient("P1"); env.get_staff("D1"); env.get_resource("ICU1")
env.list_patients("waiting")
env.available_resources("icu_bed")
env.available_staff(specialty="cardiology")
env.latest_vitals("P1"); env.vitals_series("P1"); env.low_bp("P1")
env.occupants("EB1"); env.is_busy("D1")
```

## Updates (each returns the new snapshot, or raises EnvironmentValidationError)

```python
env.add_patient({"id": "P4", "age": 81, "symptoms": ["chest_pain"]})
env.record_vitals("P1", {"timestamp": "2026-01-01T09:30:00", "heart_rate": 138,
                         "systolic_blood_pressure": 80, "oxygen_saturation": 85.0,
                         "temperature_celsius": 39.3})
env.set_resource_available("ICU1", False)
env.set_staff_available("D2", False)
env.assign("P1", staff_id="D1", resource_id="ICU1")
env.release("P1", resource_id="ICU1")
env.change_patient_status("P1", "transferred")
```

Rejected with a clear message: unknown ids, invalid symptoms/ranges, double
assignment, assigning an unavailable entity, a second bed, illegal status change.

## Event payloads (`apply_event`)

`apply_event` returns `ModuleResult` with status `ok` and the new snapshot,
or `invalid` with one `ModuleError` (`INVALID_INPUT` or `CONFLICT`) and no
state change. `source` is `"interface"` for user input and `"agent"` for the
agent's own plan actions.

| type | entity_id | payload |
|---|---|---|
| `patient_added` | new patient id | the patient fields: `{"age": 81, "symptoms": [...], "physiological_history": [...]}` (`id` optional, must equal entity_id) |
| `patient_updated` | patient id | `{"measurement": {"timestamp", "heart_rate", "systolic_blood_pressure", "oxygen_saturation", "temperature_celsius", "respiratory_rate"?}}` |
| `patient_status_changed` | patient id | `{"status": "under_treatment" \| "waiting" \| "transferred" \| "discharged"}` |
| `resource_unavailable` / `resource_available` | resource id | `{}` (extra keys such as `"reason"` are ignored) |
| `staff_unavailable` / `staff_available` | staff id | `{}` |
| `resource_assigned` / `resource_released` | patient id | `{"patient_id"?, "staff_id"?, "resource_id"?}`, at least one of staff_id/resource_id; `patient_id` defaults to entity_id |

An agent ICU escalation from an occupied emergency bed uses one atomic
`resource_assigned` event with `resource_id` (the available ICU) and
`release_resource_id` (the patient's current emergency bed). Both resources
are validated before either assignment changes, and existing staff assignments
are preserved.

## Command line

Run from the repository root after `python -m pip install -e ".[test]"`:

```powershell
python -m environment.io show
python -m environment.io replay                      # dynamic scenario, step by step
python -m environment.io add-patient P4 81 --symptoms "chest pain, shortness of breath" --vitals '{"hr":142,"bp":76,"spo2":82,"temp":38.9}'
python -m environment.io vitals P1 '{"hr":138,"bp":80,"spo2":85,"temp":39.3}'
python -m environment.io --out after.json resource-unavailable ICU1
```

Without `--out` nothing is saved, so the scenario files stay unchanged.

## Tests

```powershell
pytest tests/environment
```

## Must not own

Logical rules, predictions, search, planning, agent orchestration.
