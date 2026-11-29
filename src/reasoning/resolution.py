"""First-order resolution refutation for function-free Horn clauses."""

from collections import deque
from itertools import permutations
from collections.abc import Sequence

from shared.schemas.inference import InferenceStep, Rule

from .knowledge_base import KnowledgeBase
from .inference import NUMERIC_BUILTINS, forward_chain
from .parser import format_atom, parse_atom, parse_conclusion, parse_premise
from .unification import Substitution, apply_subst, rename_variables, unify


Literal = tuple[bool, str, tuple[str, ...]]
Clause = tuple[Literal, ...]


def _format_literal(literal: Literal) -> str:
    positive, predicate, arguments = literal
    atom = format_atom(predicate, list(arguments))
    return atom if positive else f"~{atom}"


def _format_clause(clause: Clause) -> str:
    if not clause:
        return "empty clause"
    return " OR ".join(_format_literal(literal) for literal in clause)


def _canonical_key(clause: Clause) -> tuple[str, ...]:
    candidates = permutations(clause) if len(clause) <= 6 else (clause,)
    keys: list[tuple[str, ...]] = []
    for ordering in candidates:
        variable_names: dict[str, str] = {}
        normalized: list[str] = []
        for positive, predicate, arguments in ordering:
            normalized_arguments: list[str] = []
            for argument in arguments:
                if argument.startswith("?"):
                    if argument not in variable_names:
                        variable_names[argument] = f"?v{len(variable_names)}"
                    argument = variable_names[argument]
                normalized_arguments.append(argument)
            normalized.append(
                _format_literal((positive, predicate, tuple(normalized_arguments)))
            )
        keys.append(tuple(sorted(normalized)))
    return min(keys)


def _make_initial_clauses(
    kb: KnowledgeBase,
    rules: Sequence[Rule],
) -> list[Clause]:
    clauses: list[Clause] = [
        ((True, fact.predicate, tuple(fact.arguments)),)
        for fact in kb.to_fact_list()
    ]
    for rule in rules:
        premises = [parse_premise(premise) for premise in rule.premises]
        if any(
            negative or predicate in NUMERIC_BUILTINS
            for negative, predicate, _ in premises
        ):
            # NAF and numeric built-ins are evaluated during forward saturation.
            continue
        conclusion = parse_conclusion(rule.conclusion)
        literals: list[Literal] = [
            (False, predicate, tuple(arguments))
            for _, predicate, arguments in premises
        ]
        literals.append((True, conclusion[0], tuple(conclusion[1])))
        clauses.append(tuple(literals))
    return clauses


def _standardize(clause: Clause, suffix: str) -> Clause:
    renamed = rename_variables(clause, suffix)
    if not isinstance(renamed, tuple):
        raise TypeError("Standardized clause must remain a tuple.")
    return renamed


def _resolvents(first: Clause, second: Clause) -> list[tuple[Clause, Substitution]]:
    results: list[tuple[Clause, Substitution]] = []
    for first_index, first_literal in enumerate(first):
        for second_index, second_literal in enumerate(second):
            if first_literal[0] == second_literal[0]:
                continue
            if first_literal[1] != second_literal[1]:
                continue
            if len(first_literal[2]) != len(second_literal[2]):
                continue

            subst: Substitution = {}
            for left, right in zip(first_literal[2], second_literal[2]):
                updated = unify(
                    apply_subst(left, subst),
                    apply_subst(right, subst),
                    subst,
                )
                if updated is None:
                    break
                subst = updated
            else:
                remaining = [
                    literal
                    for index, literal in enumerate(first)
                    if index != first_index
                ] + [
                    literal
                    for index, literal in enumerate(second)
                    if index != second_index
                ]
                substituted: list[Literal] = []
                for positive, predicate, arguments in remaining:
                    literal = (
                        positive,
                        predicate,
                        tuple(apply_subst(argument, subst) for argument in arguments),
                    )
                    if literal not in substituted:
                        substituted.append(literal)

                if any(
                    (not positive, predicate, arguments) in substituted
                    for positive, predicate, arguments in substituted
                ):
                    continue
                results.append((tuple(substituted), subst))
    return results


def resolution_refutation(
    kb: KnowledgeBase,
    rules: Sequence[Rule],
    goal: str,
    step_limit: int = 1000,
) -> tuple[bool, list[InferenceStep]]:
    """Prove a goal by refuting its negation; return proof status and trace."""
    if step_limit < 1:
        raise ValueError("step_limit must be at least one.")

    predicate, arguments = parse_atom(goal)
    working_kb = KnowledgeBase()
    for fact in kb.to_fact_list():
        for source in kb.sources_for(fact):
            working_kb.add_fact(fact, source=source)
    inference_trace = forward_chain(working_kb, rules)
    naf_trace = [
        step.model_copy(deep=True)
        for step in inference_trace
        if step.operation in {"negation_as_failure", "warning"}
    ]
    initial = _make_initial_clauses(working_kb, rules)
    initial.append(
        ((False, predicate, tuple(arguments)),)
    )
    goal_clause_key = _canonical_key(initial[-1])

    clauses: list[Clause] = []
    identifiers: list[str] = []
    known: set[tuple[str, ...]] = set()
    for index, clause in enumerate(initial, start=1):
        key = _canonical_key(clause)
        if key not in known:
            known.add(key)
            clauses.append(clause)
            identifiers.append(f"C{index}")

    goal_index = next(
        index
        for index, clause in enumerate(clauses)
        if _canonical_key(clause) == goal_clause_key
    )
    queue = deque(
        [goal_index]
        + [
            index
            for index in range(len(clauses))
            if index != goal_index
        ]
    )
    trace: list[InferenceStep] = naf_trace
    attempts = 0

    def numbered_trace() -> list[InferenceStep]:
        return [
            InferenceStep(
                step=index,
                operation=item.operation,
                details=item.details,
                derived_fact=item.derived_fact,
            )
            for index, item in enumerate(trace, start=1)
        ]

    while queue:
        current_index = queue.popleft()
        current = clauses[current_index]
        for other_index, other in enumerate(clauses):
            attempts += 1
            if attempts > step_limit:
                trace.append(
                    InferenceStep(
                        step=len(trace) + 1,
                        operation="resolve",
                        details=(
                            f"step limit {step_limit} reached; "
                            "proof not established"
                        ),
                    )
                )
                return False, numbered_trace()

            first = _standardize(current, f"r{attempts}a")
            second = _standardize(other, f"r{attempts}b")
            for resolvent, subst in _resolvents(first, second):
                resolvent_text = _format_clause(resolvent)
                details = (
                    f"parents {identifiers[current_index]} and "
                    f"{identifiers[other_index]}, unifier {subst}, "
                    f"resolvent {resolvent_text}"
                )
                trace.append(
                    InferenceStep(
                        step=len(trace) + 1,
                        operation="resolve",
                        details=details,
                    )
                )
                if not resolvent:
                    return True, numbered_trace()

                key = _canonical_key(resolvent)
                if key in known:
                    continue
                known.add(key)
                clauses.append(resolvent)
                identifiers.append(f"R{len(trace)}")
                queue.append(len(clauses) - 1)

    return False, numbered_trace()
