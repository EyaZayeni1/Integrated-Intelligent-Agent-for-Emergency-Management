"""Forward- and backward-chaining inference over a finite fact base."""

from collections.abc import Mapping, Sequence

from shared.schemas.inference import Fact, InferenceStep, Rule

from .knowledge_base import KnowledgeBase
from .parser import format_atom, parse_atom
from .unification import Substitution, apply_subst, rename_variables, unify


Atom = tuple[str, list[str]]


def _format_substitution(subst: Mapping[str, str]) -> str:
    bindings = ", ".join(
        f"{variable}: {apply_subst(value, subst)}"
        for variable, value in sorted(subst.items())
    )
    return "{" + bindings + "}"


def _builtin_value(atom: Atom, subst: Mapping[str, str]) -> bool | None:
    predicate, arguments = atom
    if predicate not in {"LessThan", "GreaterEq"}:
        return None
    if len(arguments) != 2:
        raise ValueError(f"{predicate} requires exactly two arguments.")
    resolved = [apply_subst(argument, subst) for argument in arguments]
    if any(argument.startswith("?") for argument in resolved):
        return False
    try:
        left, right = (float(argument) for argument in resolved)
    except ValueError as error:
        raise ValueError(f"{predicate} arguments must be numeric.") from error
    return left < right if predicate == "LessThan" else left >= right


def _match_premises(
    premises: Sequence[Atom],
    kb: KnowledgeBase,
) -> list[tuple[Substitution, list[str]]]:
    matches: list[tuple[Substitution, list[str]]] = []

    def visit(
        index: int,
        subst: Substitution,
        details: list[str],
    ) -> None:
        if index == len(premises):
            matches.append((dict(subst), details))
            return

        predicate, arguments = premises[index]
        builtin = _builtin_value((predicate, arguments), subst)
        if builtin is not None:
            if builtin:
                visit(index + 1, subst, details)
            return

        for fact in kb.facts_by_predicate(predicate):
            if len(fact.arguments) != len(arguments):
                continue
            updated = dict(subst)
            for pattern, value in zip(arguments, fact.arguments):
                result = unify(apply_subst(pattern, updated), value, updated)
                if result is None:
                    break
                updated = result
            else:
                premise_text = format_atom(
                    predicate,
                    [apply_subst(argument, subst) for argument in arguments],
                )
                fact_text = format_atom(fact.predicate, fact.arguments)
                match_detail = (
                    f"{premise_text} with {fact_text} "
                    f"{_format_substitution(updated)}"
                )
                visit(index + 1, updated, [*details, match_detail])

    visit(0, {}, [])
    return matches


def forward_chain(kb: KnowledgeBase, rules: Sequence[Rule]) -> list[InferenceStep]:
    """Apply rules until no new ground facts can be derived."""
    parsed_rules = [
        (
            rule,
            [parse_atom(premise) for premise in rule.premises],
            parse_atom(rule.conclusion),
        )
        for rule in rules
    ]
    trace: list[InferenceStep] = []
    applied: set[tuple[str, tuple[tuple[str, str], ...]]] = set()

    changed = True
    while changed:
        changed = False
        for rule, premises, conclusion in parsed_rules:
            for subst, match_details in _match_premises(premises, kb):
                application = (rule.name, tuple(sorted(subst.items())))
                if application in applied:
                    continue
                applied.add(application)

                for detail in match_details:
                    trace.append(
                        InferenceStep(
                            step=len(trace) + 1,
                            operation="unify",
                            details=detail,
                        )
                    )

                predicate, arguments = conclusion
                derived = Fact(
                    predicate=predicate,
                    arguments=[
                        apply_subst(argument, subst)
                        for argument in arguments
                    ],
                )
                if any(argument.startswith("?") for argument in derived.arguments):
                    continue

                conclusion_text = format_atom(predicate, arguments)
                premise_text = " AND ".join(
                    format_atom(name, values) for name, values in premises
                )
                trace.append(
                    InferenceStep(
                        step=len(trace) + 1,
                        operation="apply_rule",
                        details=(
                            f"{rule.name}: {premise_text} -> {conclusion_text} "
                            f"{_format_substitution(subst)}"
                        ),
                        derived_fact=derived,
                    )
                )
                if kb.add_fact(derived, source="derived"):
                    changed = True

    return trace


def backward_chain(
    kb: KnowledgeBase,
    rules: Sequence[Rule],
    goal: str,
) -> bool:
    """Return whether the goal can be proved, stopping recursive cycles."""
    parsed_rules = [
        (
            rule,
            [parse_atom(premise) for premise in rule.premises],
            parse_atom(rule.conclusion),
        )
        for rule in rules
    ]
    goal_atom = parse_atom(goal)
    active: set[str] = set()
    call_number = 0

    def prove(atom: Atom, subst: Substitution) -> bool:
        nonlocal call_number
        resolved_atom = (
            atom[0],
            [apply_subst(argument, subst) for argument in atom[1]],
        )
        goal_text = format_atom(*resolved_atom)
        if goal_text in active:
            return False

        builtin = _builtin_value(resolved_atom, {})
        if builtin is not None:
            return builtin

        for fact in kb.facts_by_predicate(resolved_atom[0]):
            if len(fact.arguments) != len(resolved_atom[1]):
                continue
            updated = dict(subst)
            for pattern, value in zip(resolved_atom[1], fact.arguments):
                result = unify(apply_subst(pattern, updated), value, updated)
                if result is None:
                    break
                updated = result
            else:
                return True

        active.add(goal_text)
        try:
            for rule, premises, conclusion in parsed_rules:
                if conclusion[0] != resolved_atom[0]:
                    continue
                call_number += 1
                renamed_premises = rename_variables(
                    premises,
                    str(call_number),
                )
                renamed_conclusion = rename_variables(
                    conclusion,
                    str(call_number),
                )
                assert isinstance(renamed_premises, list)
                assert isinstance(renamed_conclusion, tuple)
                if len(renamed_conclusion[1]) != len(resolved_atom[1]):
                    continue

                updated = dict(subst)
                for pattern, value in zip(
                    renamed_conclusion[1],
                    resolved_atom[1],
                ):
                    result = unify(apply_subst(pattern, updated), value, updated)
                    if result is None:
                        break
                    updated = result
                else:
                    if all(
                        prove(premise, updated)
                        for premise in renamed_premises
                    ):
                        return True
            return False
        finally:
            active.remove(goal_text)

    return prove(goal_atom, {})
