"""Finite, stratified inference with a simulation closed-world assumption.

Negation as failure is appropriate here because each rebuild uses a complete
simulation snapshot; absence from its completed lower stratum means no fact is
known for that cycle, not that a real-world condition is false.
"""

from collections.abc import Mapping, Sequence

from shared.schemas.inference import Fact, InferenceStep, Rule

from .knowledge_base import KnowledgeBase
from .parser import format_atom, parse_atom, parse_conclusion, parse_premise
from .unification import Substitution, apply_subst, rename_variables, unify


Atom = tuple[str, list[str]]
Premise = tuple[bool, str, list[str]]
NUMERIC_BUILTINS = {"LessThan", "GreaterEq"}


def _format_substitution(subst: Mapping[str, str]) -> str:
    bindings = ", ".join(
        f"{variable}: {apply_subst(value, subst)}"
        for variable, value in sorted(subst.items())
    )
    return "{" + bindings + "}"


def _builtin_value(
    atom: Atom,
    subst: Mapping[str, str],
    warnings: set[str] | None = None,
) -> bool | None:
    predicate, arguments = atom
    if predicate not in NUMERIC_BUILTINS:
        return None
    if len(arguments) != 2:
        if warnings is not None:
            warnings.add(
                f"{predicate}({', '.join(arguments)}) failed: "
                "expected exactly two numeric arguments"
            )
        return False
    resolved = [apply_subst(argument, subst) for argument in arguments]
    if any(argument.startswith("?") for argument in resolved):
        if warnings is not None:
            warnings.add(
                f"{predicate}({', '.join(resolved)}) failed: "
                "unbound numeric argument"
            )
        return False
    try:
        left, right = (float(argument) for argument in resolved)
    except (TypeError, ValueError):
        if warnings is not None:
            warnings.add(
                f"{predicate}({', '.join(resolved)}) failed: "
                "non-numeric argument"
            )
        return False
    return left < right if predicate == "LessThan" else left >= right


def stratify_rules(rules: Sequence[Rule]) -> dict[str, int]:
    """Validate negation safety and return a valid predicate stratum map."""
    parsed: list[tuple[Rule, list[Premise], Atom]] = []
    predicates: set[str] = set()
    constraints: list[tuple[str, str, int]] = []

    for rule in rules:
        premises = [parse_premise(premise) for premise in rule.premises]
        conclusion = parse_conclusion(rule.conclusion)
        head = conclusion[0]
        predicates.add(head)

        positive_variables = {
            argument
            for negative, predicate, arguments in premises
            if not negative
            for argument in arguments
            if argument.startswith("?")
        }
        for negative, predicate, arguments in premises:
            if negative:
                missing = {
                    argument
                    for argument in arguments
                    if argument.startswith("?")
                } - positive_variables
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(
                        f"Rule {rule.name} has unsafe NOT variable(s): {names}."
                    )
            if predicate in NUMERIC_BUILTINS:
                continue
            predicates.add(predicate)
            constraints.append(
                (head, predicate, 1 if negative else 0)
            )
        parsed.append((rule, premises, conclusion))

    strata = {predicate: 0 for predicate in predicates}
    for _ in range(len(predicates) + 1):
        changed = False
        for head, body, weight in constraints:
            required = strata[body] + weight
            if strata[head] < required:
                strata[head] = required
                changed = True
        if not changed:
            return strata

    raise ValueError("Rule set is not stratifiable: a negative dependency cycle exists.")


def _match_premises(
    premises: Sequence[Premise],
    kb: KnowledgeBase,
) -> tuple[
    list[tuple[Substitution, list[tuple[str, str]]]],
    list[str],
]:
    matches: list[tuple[Substitution, list[tuple[str, str]]]] = []
    warnings: set[str] = set()

    def visit(
        remaining: Sequence[Premise],
        subst: Substitution,
        trace_details: list[tuple[str, str]],
    ) -> None:
        if not remaining:
            matches.append((dict(subst), trace_details))
            return

        negative, predicate, arguments = remaining[0]
        rest = remaining[1:]
        resolved_arguments = [
            apply_subst(argument, subst)
            for argument in arguments
        ]

        if negative:
            if any(argument.startswith("?") for argument in resolved_arguments):
                return
            query_fact = Fact(
                predicate=predicate,
                arguments=resolved_arguments,
            )
            if kb.has_fact(query_fact):
                return
            detail = (
                f"NOT {format_atom(predicate, resolved_arguments)} holds: no proof"
            )
            visit(
                rest,
                subst,
                [*trace_details, ("negation_as_failure", detail)],
            )
            return

        builtin = _builtin_value((predicate, arguments), subst, warnings)
        if builtin is not None:
            if builtin:
                visit(rest, subst, trace_details)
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
                    resolved_arguments,
                )
                fact_text = format_atom(fact.predicate, fact.arguments)
                match_detail = (
                    f"{premise_text} with {fact_text} "
                    f"{_format_substitution(updated)}"
                )
                visit(
                    rest,
                    updated,
                    [*trace_details, ("unify", match_detail)],
                )

    ordered = [
        premise for premise in premises if not premise[0]
    ] + [
        premise for premise in premises if premise[0]
    ]
    visit(ordered, {}, [])
    return matches, sorted(warnings)


def forward_chain(
    kb: KnowledgeBase,
    rules: Sequence[Rule],
    strata: Mapping[str, int] | None = None,
) -> list[InferenceStep]:
    """Apply each stratum to a fixpoint before evaluating higher strata."""
    strata = dict(strata or stratify_rules(rules))
    parsed_rules = [
        (
            rule,
            [parse_premise(premise) for premise in rule.premises],
            parse_conclusion(rule.conclusion),
        )
        for rule in rules
    ]
    trace: list[InferenceStep] = []
    applied: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    warned: set[tuple[str, str]] = set()

    for stratum in sorted(set(strata.values())):
        changed = True
        while changed:
            changed = False
            for rule, premises, conclusion in parsed_rules:
                if strata.get(conclusion[0], 0) != stratum:
                    continue
                matches, warnings = _match_premises(premises, kb)
                for warning in warnings:
                    warning_key = (rule.name, warning)
                    if warning_key not in warned:
                        warned.add(warning_key)
                        trace.append(
                            InferenceStep(
                                step=len(trace) + 1,
                                operation="warning",
                                details=f"{rule.name}: {warning}",
                            )
                        )
                for subst, match_details in matches:
                    application = (rule.name, tuple(sorted(subst.items())))
                    if application in applied:
                        continue
                    applied.add(application)

                    for operation, detail in match_details:
                        trace.append(
                            InferenceStep(
                                step=len(trace) + 1,
                                operation=operation,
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
                    if any(
                        argument.startswith("?")
                        for argument in derived.arguments
                    ):
                        continue

                    premise_text = " AND ".join(
                        ("NOT " if negative else "")
                        + format_atom(name, values)
                        for negative, name, values in premises
                    )
                    conclusion_text = format_atom(predicate, arguments)
                    trace.append(
                        InferenceStep(
                            step=len(trace) + 1,
                            operation="apply_rule",
                            details=(
                                f"{rule.name}: {premise_text} -> "
                                f"{conclusion_text} {_format_substitution(subst)}"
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
    trace: list[InferenceStep] | None = None,
) -> bool:
    """Return whether the goal can be proved, stopping recursive cycles."""
    stratify_rules(rules)
    parsed_rules = [
        (
            rule,
            [parse_premise(premise) for premise in rule.premises],
            parse_conclusion(rule.conclusion),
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

        builtin_warnings: set[str] = set()
        builtin = _builtin_value(
            resolved_atom,
            {},
            builtin_warnings if trace is not None else None,
        )
        if trace is not None:
            for warning in sorted(builtin_warnings):
                trace.append(
                    InferenceStep(
                        step=len(trace) + 1,
                        operation="warning",
                        details=warning,
                    )
                )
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
                    if prove_premises(renamed_premises, updated):
                        return True
            return False
        finally:
            active.remove(goal_text)

    def prove_premises(
        premises: Sequence[Premise],
        subst: Substitution,
    ) -> bool:
        ordered = [
            premise for premise in premises if not premise[0]
        ] + [
            premise for premise in premises if premise[0]
        ]
        for negative, predicate, arguments in ordered:
            resolved = (
                predicate,
                [apply_subst(argument, subst) for argument in arguments],
            )
            if negative:
                if any(argument.startswith("?") for argument in resolved[1]):
                    return False
                if prove(resolved, {}):
                    return False
                if trace is not None:
                    trace.append(
                        InferenceStep(
                            step=len(trace) + 1,
                            operation="negation_as_failure",
                            details=(
                                f"NOT {format_atom(*resolved)} holds: no proof"
                            ),
                        )
                    )
                continue
            if not prove(resolved, subst):
                return False
        return True

    return prove(goal_atom, {})
