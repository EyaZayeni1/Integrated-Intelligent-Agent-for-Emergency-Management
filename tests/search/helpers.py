"""Small builders for Member 4 tests (synthetic, no other member's code)."""

from datetime import datetime

from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import Fact, LogicalInferenceResult
from shared.schemas.patient import Patient
from shared.schemas.resource import HospitalResource, ResourceType
from shared.schemas.staff import MedicalStaff, StaffSpecialty


def doctor(id_, specialty="general", available=True, patients=()):
    return MedicalStaff(id=id_, name=id_, role="doctor",
                        specialty=StaffSpecialty(specialty), available=available,
                        assigned_patient_ids=list(patients))


def bed(id_, kind="emergency_bed", available=True):
    return HospitalResource(id=id_, type=ResourceType(kind), available=available)


def patient(id_, status="waiting", staff=(), resources=()):
    return Patient(id=id_, age=50, status=status, assigned_staff_ids=list(staff),
                   assigned_resource_ids=list(resources))


def snapshot(patients, staff, resources, revision=1, constraints=None):
    return EnvironmentState(
        state_id="TEST", revision=revision, timestamp=datetime(2026, 1, 1, 9, 0),
        patients=patients, staff=staff, resources=resources,
        constraints=constraints or {"max_patients_per_doctor": 2,
                                    "max_patients_per_bed": 1},
    )


def facts(*items):
    """facts("CriticalRisk(P1)", "RequiresSpecialist(P1,cardiology)")"""
    result = []
    for item in items:
        predicate, _, rest = item.partition("(")
        result.append(Fact(predicate=predicate,
                           arguments=[a.strip() for a in rest.rstrip(")").split(",")]))
    return LogicalInferenceResult(conclusions=result, trace=[])


def critical(pid, specialty="cardiology"):
    return [f"CriticalRisk({pid})", f"RequiresICU({pid})",
            f"RequiresSpecialist({pid},{specialty})"]


def stable(pid):
    return [f"RequiresEmergencyBed({pid})", f"RequiresGeneralDoctor({pid})"]


def standard_hospital(extra_patients=()):
    """P1-P3 + extras, D1 cardiology, D2 general, ICU1, EB1, EB2 (like M1)."""
    ids = ["P1", "P2", "P3", *extra_patients]
    return snapshot(
        [patient(i) for i in ids],
        [doctor("D1", "cardiology"), doctor("D2", "general")],
        [bed("ICU1", "icu_bed"), bed("EB1"), bed("EB2")],
    )
