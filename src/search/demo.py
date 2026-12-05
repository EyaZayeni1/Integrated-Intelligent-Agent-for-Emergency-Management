"""Member 4 demo: allocation examples and UCS vs A* comparison.

Run from the repository root:

    python -m search.demo

Scenarios 1-3 use the real pipeline (Member 1 environment -> Member 3
predictions -> Member 2 reasoning) so the requirements are *derived*, never
typed by hand. Scenario 4 is a larger synthetic case (hand-written facts) to
make the difference between UCS and A* visible.

Educational simulation only: no real medical advice.
"""

from __future__ import annotations

from datetime import datetime

from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact, LogicalInferenceResult
from shared.schemas.patient import Patient
from shared.schemas.resource import HospitalResource, ResourceType
from shared.schemas.staff import MedicalStaff, StaffSpecialty

from .service import AllocationService


def derive(snapshot: EnvironmentState) -> LogicalInferenceResult:
    """Run Member 3 + Member 2 like the agent does (demo only)."""
    from prediction import RiskPredictor
    from reasoning.service import ReasoningService

    predictor = RiskPredictor()
    predictions = []
    for patient in snapshot.patients:
        if patient.status.value not in {"transferred", "discharged"}:
            predictions.extend(predictor.predict_all(patient))
    latest = snapshot.model_copy(deep=True)
    for patient in latest.patients:
        patient.physiological_history = patient.physiological_history[-1:]
    result = ReasoningService().rebuild(latest, predictions)
    if result.data is None:
        raise RuntimeError(f"Reasoning failed: {result.errors}")
    return result.data


def large_case(patients: int = 8) -> tuple[EnvironmentState, LogicalInferenceResult]:
    """Synthetic emergency: more needs than resources."""
    ids = [f"P{i}" for i in range(1, patients + 1)]
    snapshot = EnvironmentState(
        state_id="SEARCH-LARGE",
        revision=1,
        timestamp=datetime(2026, 1, 1, 10, 0),
        patients=[Patient(id=pid, age=50) for pid in ids],
        staff=[
            MedicalStaff(id="D1", name="Dr. Cardio", role="doctor",
                         specialty=StaffSpecialty.CARDIOLOGY),
            MedicalStaff(id="D2", name="Dr. General", role="doctor",
                         specialty=StaffSpecialty.GENERAL),
            MedicalStaff(id="D3", name="Dr. Emergency", role="doctor",
                         specialty=StaffSpecialty.EMERGENCY),
        ],
        resources=[
            HospitalResource(id="ICU1", type=ResourceType.ICU_BED),
            HospitalResource(id="EB1", type=ResourceType.EMERGENCY_BED),
            HospitalResource(id="EB2", type=ResourceType.EMERGENCY_BED),
            HospitalResource(id="EB3", type=ResourceType.EMERGENCY_BED),
        ],
        constraints={"max_patients_per_doctor": 2, "max_patients_per_bed": 1},
    )
    facts: list[Fact] = []
    for n, pid in enumerate(ids, start=1):
        if n <= 2:  # two critical patients, one ICU bed
            facts += [Fact(predicate="CriticalRisk", arguments=[pid]),
                      Fact(predicate="RequiresICU", arguments=[pid]),
                      Fact(predicate="RequiresSpecialist", arguments=[pid, "cardiology"])]
        else:
            if n <= 4:
                facts.append(Fact(predicate="HighRisk", arguments=[pid]))
            facts += [Fact(predicate="RequiresEmergencyBed", arguments=[pid]),
                      Fact(predicate="RequiresGeneralDoctor", arguments=[pid])]
    return snapshot, LogicalInferenceResult(conclusions=facts, trace=[])


def print_result(title: str, result) -> None:
    print(f"\n=== {title} ===")
    print(f"status: {result.status.value}")
    for error in result.errors:
        print(f"error: {error.code.value}: {error.message}")
    if result.data is None or result.data.allocation is None:
        return
    for a in result.data.allocation.assignments:
        target = a.staff_id or a.resource_id
        print(f"  {a.patient_id} <- {target:5} ({a.requirement})")
    for line in result.data.trace:
        if line.startswith(("Unmet", "Blocked", "Already")):
            print(f"  {line}")
    print(f"  cost = {result.data.allocation.estimated_cost:.2f}")


def print_comparison(title: str, service: AllocationService, snapshot, inference) -> None:
    print(f"\n--- UCS vs A*: {title} ---")
    print(f"{'strategy':8} {'explored':>9} {'generated':>10} {'peak':>6} "
          f"{'time ms':>8} {'cost':>8} {'assigned':>9}")
    for name, result in service.compare_strategies(snapshot, inference).items():
        stats = result.data.statistics
        assigned = len(result.data.allocation.assignments) if result.data.allocation else 0
        print(f"{name:8} {stats.explored_states:>9} {stats.generated_states:>10} "
              f"{stats.queue_peak_size:>6} {stats.execution_time_ms:>8.2f} "
              f"{stats.solution_cost:>8.2f} {assigned:>9}")


def main() -> None:
    from environment.io import load_environment

    full = AllocationService(scope="all")

    env = load_environment()
    snapshot = env.get_snapshot()
    inference = derive(snapshot)
    print_result("1. Initial situation (P1 critical, P2 and P3 stable)",
                 full.allocate(snapshot, inference, "a_star"))
    print_comparison("initial situation", full, snapshot, inference)

    env.add_patient({
        "id": "P4", "age": 81, "symptoms": ["chest_pain", "shortness_of_breath"],
        "physiological_history": [{
            "timestamp": "2026-01-01T09:10:00", "heart_rate": 142,
            "systolic_blood_pressure": 76, "oxygen_saturation": 82.0,
            "temperature_celsius": 38.9,
        }],
    })
    snapshot = env.get_snapshot()
    print_result("2. Critical P4 arrives (two critical patients, one ICU bed)",
                 full.allocate(snapshot, derive(snapshot), "a_star"))

    env.set_resource_available("ICU1", False)
    snapshot = env.get_snapshot()
    print_result("3. ICU1 out of service",
                 full.allocate(snapshot, derive(snapshot), "a_star"))

    snapshot, inference = large_case(8)
    print_result("4. Large case: 8 patients, 3 doctors, 1 ICU, 3 emergency beds",
                 full.allocate(snapshot, inference, "a_star"))
    print_comparison("large case (8 patients)", full, snapshot, inference)
    snapshot, inference = large_case(10)
    print_comparison("large case (10 patients)", full, snapshot, inference)


if __name__ == "__main__":
    main()
