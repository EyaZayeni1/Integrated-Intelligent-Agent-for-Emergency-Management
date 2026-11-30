# Member 1 - Environment and Knowledge Representation

## Responsibility

Represent patients, medical staff, beds, equipment, assignments, waiting
patients, and environment revisions.

## Interface

Implement `shared/contracts/environment_port.py`.

## Inputs

- Structured patient and staff data.
- `EnvironmentEvent` events.
- Initial scenario JSON.

## Outputs

- `EnvironmentState` snapshots.
- `ModuleResult[EnvironmentState]` event results.

## Owns

- Entity data.
- Resource availability.
- Environment revisions.
- Event application.

## Must not own

- Logical rules.
- Predictions.
- Search.
- Planning.
- Agent orchestration.

