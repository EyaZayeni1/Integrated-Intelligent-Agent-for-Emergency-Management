"""Unification helpers for the reasoning package's atomic terms."""

from collections.abc import Mapping


Substitution = dict[str, str]


def _is_variable(term: str) -> bool:
    return term.startswith("?")


def apply_subst(term: str, subst: Mapping[str, str]) -> str:
    """Follow substitution bindings until the term is fully resolved."""
    seen: set[str] = set()
    while _is_variable(term) and term in subst and term not in seen:
        seen.add(term)
        term = subst[term]
    return term


def unify(
    a: str,
    b: str,
    subst: Mapping[str, str] | None = None,
) -> Substitution | None:
    """Unify two constants or variables, returning bindings or None."""
    result = dict(subst or {})
    a = apply_subst(a, result)
    b = apply_subst(b, result)
    if a == b:
        return result

    if _is_variable(a):
        # Terms are atomic: there are no function symbols to contain this variable.
        result[a] = b
    elif _is_variable(b):
        result[b] = a
    else:
        return None

    return {
        variable: apply_subst(value, result)
        for variable, value in result.items()
    }


def rename_variables(value: object, suffix: str) -> object:
    """Return a structure with each variable renamed consistently."""
    renamed: dict[str, str] = {}

    def rename(item: object) -> object:
        if isinstance(item, str):
            if not _is_variable(item):
                return item
            if item not in renamed:
                renamed[item] = f"{item}_{suffix}"
            return renamed[item]
        if isinstance(item, tuple):
            return tuple(rename(part) for part in item)
        if isinstance(item, list):
            return [rename(part) for part in item]
        if isinstance(item, dict):
            return {
                rename(key): rename(part)
                for key, part in item.items()
            }
        return item

    return rename(value)
