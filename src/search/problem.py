"""Formalisation of resource allocation as a state-space search problem.

Educational simulation only: no real medical advice.

Inputs (read-only)
------------------
* ``EnvironmentState`` from Member 1: who is waiting, which staff and
  resources exist, ``available`` flags, current assignments and the capacity
  rules in ``constraints``.
* ``LogicalInferenceResult`` from Member 2: the requirement facts
  (``RequiresICU``, ``RequiresEmergencyBed``, ``RequiresSpecialist``,
  ``RequiresGeneralDoctor``) and the priority facts (``CriticalRisk``,
  ``HighRisk``, ``RequiresUrgentEvaluation``).

Problem definition
------------------
* Requirements ``R = [r0, ..., r(k-1)]`` are extracted from the conclusions
  and sorted by priority (critical first), then patient id, then kind
  (doctor before bed). The order is fixed, so every requirement is decided
  exactly once.
* **State**: ``(i, capacities, choices)`` where ``i`` is the index of the
  next undecided requirement, ``capacities`` is the remaining capacity of
  every allocatable staff member / resource, and ``choices`` is the decision
  made for ``r0..r(i-1)``.
* **Initial state**: ``i = 0``, capacities read from the snapshot, no choice.
* **Actions** for requirement ``ri``:
    - ``Assign(ri, x)`` for every compatible ``x`` with remaining capacity
      (``AssignDoctor(P1, D1)``, ``ReserveICU(P1, ICU1)``,
      ``AssignEmergencyBed(P2, EB1)``);
    - ``Defer(ri)``: leave the requirement unmet in this cycle.
* **Transition**: ``Assign`` decrements the capacity of ``x``; both actions
  move to ``i + 1``.
* **Goal test**: ``i == k`` (every requirement decided). A goal is *fully
  satisfied* when no critical requirement was deferred; otherwise the
  service reports ``NO_FEASIBLE_ALLOCATION``.
* **Cost**: see ``costs.py``.

Nothing here imports another member's package: the capacity rules mirror
Member 1's documented semantics (``environment/README.md``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from shared.schemas.environment import EnvironmentState
from shared.schemas.inference import LogicalInferenceResult
from shared.schemas.patient import PatientStatus
from shared.schemas.resource import ResourceType


DEFAULT_MAX_PATIENTS_PER_DOCTOR = 2
DEFAULT_MAX_PATIENTS_PER_BED = 1
BED_TYPES = {ResourceType.ICU_BED.value, ResourceType.EMERGENCY_BED.value}
FINAL_STATUSES = {PatientStatus.TRANSFERRED, PatientStatus.DISCHARGED}


class Priority(int, Enum):
    """Patient priority derived from Member 2's conclusions."""

    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


class RequirementKind(str, Enum):
    DOCTOR = "doctor"
    BED = "bed"


@dataclass(frozen=True)
class Requirement:
    """One need of one patient, e.g. ``RequiresICU(P1)``."""

    patient_id: str
    kind: RequirementKind
    # For a bed: the resource type (icu_bed / emergency_bed).
    # For a doctor: the wanted specialty, or None for "any doctor".
    target: str | None
    priority: Priority
    source_fact: str

    def label(self) -> str:
        return self.source_fact


@dataclass(frozen=True)
class Candidate:
    """A staff member or resource that can be allocated."""

    id: str
    is_staff: bool
    kind: str  # specialty for doctors, resource type for resources
    current_load: int


@dataclass
class AllocationProblem:
    """Everything the search needs, built once per call."""

    state_revision: int
    requirements: list[Requirement]
    candidates: dict[str, Candidate]
    initial_capacities: tuple[tuple[str, int], ...]
    notes: list[str] = field(default_factory=list)
    already_satisfied: list[str] = field(default_factory=list)
    blocked: list[tuple[Requirement, str]] = field(default_factory=list)

    @property
    def capacity_ids(self) -> tuple[str, ...]:
        return tuple(item_id for item_id, _ in self.initial_capacities)

    def compatible(self, requirement: Requirement) -> list[Candidate]:
        """Candidates that may serve a requirement (capacity ignored)."""
        if requirement.kind is RequirementKind.BED:
            return [
                c
                for c in self.candidates.values()
                if not c.is_staff and c.kind == requirement.target
            ]
        return [c for c in self.candidates.values() if c.is_staff]


# --- Helpers on the snapshot (mirror Member 1's semantics) -----------------


def _capacity(snapshot: EnvironmentState, key: str, default: int) -> int:
    value = snapshot.constraints.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return default
    return value


def occupants(snapshot: EnvironmentState, resource_id: str) -> list[str]:
    """Patients using a resource (same rule as ``Environment.occupants``)."""
    return [p.id for p in snapshot.patients if resource_id in p.assigned_resource_ids]


def remaining_capacity(snapshot: EnvironmentState) -> dict[str, int]:
    """How many more patients each doctor / bed can take right now.

    ``available == False`` means "cannot be allocated now" (full or out of
    service), so it gives 0 whatever the counts say.
    """
    per_doctor = _capacity(
        snapshot, "max_patients_per_doctor", DEFAULT_MAX_PATIENTS_PER_DOCTOR
    )
    per_bed = _capacity(snapshot, "max_patients_per_bed", DEFAULT_MAX_PATIENTS_PER_BED)
    result: dict[str, int] = {}
    for member in snapshot.staff:
        if member.role != "doctor":
            continue
        free = per_doctor - len(member.assigned_patient_ids)
        result[member.id] = max(0, free) if member.available else 0
    for resource in snapshot.resources:
        if resource.type.value not in BED_TYPES:
            continue
        free = per_bed - len(occupants(snapshot, resource.id))
        result[resource.id] = max(0, free) if resource.available else 0
    return result


def _natural_key(identifier: str) -> tuple[str, int, str]:
    match = re.match(r"^([A-Za-z_]+)(\d+)$", identifier)
    if match:
        return (match.group(1), int(match.group(2)), "")
    return (identifier, 0, identifier)


# --- Building the problem ---------------------------------------------------


def _facts(inference: LogicalInferenceResult) -> dict[str, set[tuple[str, ...]]]:
    facts: dict[str, set[tuple[str, ...]]] = {}
    for fact in inference.conclusions:
        args = tuple(str(a).strip() for a in fact.arguments)
        facts.setdefault(fact.predicate, set()).add(args)
    return facts


def _priority(patient_id: str, facts: dict[str, set[tuple[str, ...]]]) -> Priority:
    if (patient_id,) in facts.get("CriticalRisk", set()):
        return Priority.CRITICAL
    if (patient_id,) in facts.get("HighRisk", set()) or (patient_id,) in facts.get(
        "RequiresUrgentEvaluation", set()
    ):
        return Priority.HIGH
    return Priority.NORMAL


def build_problem(
    snapshot: EnvironmentState,
    inference: LogicalInferenceResult,
    scope: str = "all",
) -> AllocationProblem:
    """Turn Member 2's conclusions into an ordered list of requirements.

    ``scope="critical"`` keeps only the patients with ``CriticalRisk`` (the
    behaviour of ``MockAllocator``); ``scope="all"`` keeps every patient with
    a requirement fact.
    """
    facts = _facts(inference)
    patients = {p.id: p for p in snapshot.patients}
    staff = {s.id: s for s in snapshot.staff}
    resources = {r.id: r for r in snapshot.resources}
    notes: list[str] = []

    def known(patient_id: str) -> bool:
        if patient_id not in patients:
            notes.append(f"Ignored conclusions about unknown patient {patient_id}.")
            return False
        if patients[patient_id].status in FINAL_STATUSES:
            notes.append(
                f"Ignored {patient_id}: status is {patients[patient_id].status.value}."
            )
            return False
        return True

    beds: dict[str, tuple[str, str]] = {}  # patient -> (resource type, fact)
    doctors: dict[str, tuple[str | None, str]] = {}  # patient -> (specialty, fact)

    for (pid,) in sorted(facts.get("RequiresICU", set()), key=lambda a: _natural_key(a[0])):
        beds[pid] = (ResourceType.ICU_BED.value, f"RequiresICU({pid})")
    for (pid,) in sorted(
        facts.get("RequiresEmergencyBed", set()), key=lambda a: _natural_key(a[0])
    ):
        if pid in beds:
            notes.append(
                f"{pid} has RequiresICU and RequiresEmergencyBed; the ICU need wins."
            )
            continue
        beds[pid] = (ResourceType.EMERGENCY_BED.value, f"RequiresEmergencyBed({pid})")
    for args in sorted(facts.get("RequiresSpecialist", set())):
        if len(args) != 2:
            continue
        pid, specialty = args[0], args[1].lower()
        doctors[pid] = (specialty, f"RequiresSpecialist({pid},{specialty})")
    for (pid,) in sorted(facts.get("RequiresGeneralDoctor", set())):
        if pid not in doctors:
            doctors[pid] = ("general", f"RequiresGeneralDoctor({pid})")
    # A critical patient always needs a doctor, even with the mock vocabulary
    # (CriticalRisk + RequiresICU only).
    for (pid,) in facts.get("CriticalRisk", set()):
        if pid not in doctors:
            doctors[pid] = (None, f"CriticalRisk({pid})")
        if pid not in beds:
            notes.append(f"{pid} is critical but RequiresICU was not derived; no bed asked.")

    requirements: list[Requirement] = []
    already: list[str] = []
    blocked: list[tuple[Requirement, str]] = []
    for pid in sorted(set(beds) | set(doctors), key=_natural_key):
        if not known(pid):
            continue
        priority = _priority(pid, facts)
        if scope == "critical" and priority is not Priority.CRITICAL:
            continue
        patient = patients[pid]

        if pid in doctors:
            specialty, fact = doctors[pid]
            req = Requirement(pid, RequirementKind.DOCTOR, specialty, priority, fact)
            assigned_doctors = [
                staff[s] for s in patient.assigned_staff_ids
                if s in staff and staff[s].role == "doctor"
            ]
            if any(
                specialty in (None, "general") or d.specialty.value == specialty
                for d in assigned_doctors
            ):
                already.append(f"{fact}: already followed by "
                               f"{', '.join(d.id for d in assigned_doctors)}.")
            else:
                requirements.append(req)

        if pid in beds:
            bed_type, fact = beds[pid]
            req = Requirement(pid, RequirementKind.BED, bed_type, priority, fact)
            current_beds = [
                resources[r] for r in patient.assigned_resource_ids
                if r in resources and resources[r].type.value in BED_TYPES
            ]
            if any(b.type.value == bed_type for b in current_beds):
                already.append(f"{fact}: already in {current_beds[0].id}.")
            elif (
                bed_type == ResourceType.ICU_BED.value
                and current_beds
                and all(
                    bed.type.value == ResourceType.EMERGENCY_BED.value
                    for bed in current_beds
                )
            ):
                requirements.append(req)
                notes.append(
                    f"{pid} requires an atomic transition from "
                    f"{', '.join(bed.id for bed in current_beds)} to an ICU bed."
                )
            elif current_beds:
                # One bed per patient (Member 1): a release must happen first.
                blocked.append(
                    (req, f"{pid} already occupies {current_beds[0].id}; "
                          "it must be released before a new bed is reserved.")
                )
            else:
                requirements.append(req)

    order = {RequirementKind.DOCTOR: 0, RequirementKind.BED: 1}
    requirements.sort(
        key=lambda r: (-r.priority.value, _natural_key(r.patient_id), order[r.kind])
    )

    capacities = remaining_capacity(snapshot)
    candidates: dict[str, Candidate] = {}
    for member in snapshot.staff:
        if member.id in capacities:
            candidates[member.id] = Candidate(
                member.id, True, member.specialty.value, len(member.assigned_patient_ids)
            )
    for resource in snapshot.resources:
        if resource.id in capacities:
            candidates[resource.id] = Candidate(
                resource.id, False, resource.type.value, len(occupants(snapshot, resource.id))
            )
    ordered_ids = sorted(capacities, key=_natural_key)
    return AllocationProblem(
        state_revision=snapshot.revision,
        requirements=requirements,
        candidates=candidates,
        initial_capacities=tuple((i, capacities[i]) for i in ordered_ids),
        notes=notes,
        already_satisfied=already,
        blocked=blocked,
    )
