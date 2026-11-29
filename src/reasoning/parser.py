"""Parser and formatter for simple predicate atoms."""

import re


_PREDICATE_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def parse_atom(atom: str) -> tuple[str, list[str]]:
    """Parse an atom such as ``HasSymptom(?x, chest_pain)``."""
    if not isinstance(atom, str):
        raise ValueError("Atom must be a string.")

    text = atom.strip()
    opening = text.find("(")
    if opening <= 0 or not text.endswith(")"):
        raise ValueError("Atom must have the form Predicate(arg, ...).")

    predicate = text[:opening].strip()
    if not _PREDICATE_PATTERN.fullmatch(predicate):
        raise ValueError(f"Invalid predicate name: {predicate!r}.")

    argument_text = text[opening + 1 : -1]
    if "(" in argument_text or ")" in argument_text:
        raise ValueError("Nested function symbols are not supported.")
    if not argument_text.strip():
        return predicate, []

    arguments = [argument.strip() for argument in argument_text.split(",")]
    if any(not argument for argument in arguments):
        raise ValueError("Atom arguments must be non-empty.")
    if any(any(character.isspace() for character in argument) for argument in arguments):
        raise ValueError("Atom arguments cannot contain whitespace.")
    if any("," in argument for argument in arguments):
        raise ValueError("Atom arguments cannot contain commas.")

    return predicate, arguments


def parse_premise(premise: str) -> tuple[bool, str, list[str]]:
    """Parse a positive or ``NOT``-prefixed rule premise."""
    if not isinstance(premise, str):
        raise ValueError("Rule premise must be a string.")

    text = premise.strip()
    if text.startswith("NOT "):
        atom = text[4:].strip()
        if atom.startswith("NOT ") or not atom:
            raise ValueError("A premise may contain only one leading NOT.")
        predicate, arguments = parse_atom(atom)
        return True, predicate, arguments
    if text.startswith("NOT") or text.lower().startswith("not "):
        raise ValueError("Negation must use the exact prefix 'NOT '.")

    predicate, arguments = parse_atom(text)
    return False, predicate, arguments


def parse_conclusion(conclusion: str) -> tuple[str, list[str]]:
    """Parse a rule conclusion and reject negation in the head."""
    if isinstance(conclusion, str) and conclusion.strip().startswith("NOT "):
        raise ValueError("Rule conclusions cannot be negated.")
    return parse_atom(conclusion)


def format_atom(predicate: str, arguments: list[str]) -> str:
    """Format a predicate and its arguments as a simple atom."""
    if not isinstance(predicate, str) or not _PREDICATE_PATTERN.fullmatch(predicate):
        raise ValueError(f"Invalid predicate name: {predicate!r}.")
    if any(
        not isinstance(argument, str)
        or not argument
        or any(character.isspace() or character in "()," for character in argument)
        for argument in arguments
    ):
        raise ValueError("Atom arguments must be non-empty tokens.")
    return f"{predicate}({', '.join(arguments)})"
