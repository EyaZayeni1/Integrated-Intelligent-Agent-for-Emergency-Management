"""Deterministic storage for ground logical facts and their sources."""

from shared.schemas.inference import Fact


FACT_SOURCES = frozenset({"asserted", "ml", "dl", "derived"})


class KnowledgeBase:
    """Store unique ground facts with one or more source labels."""

    def __init__(self) -> None:
        self._sources: dict[tuple[str, tuple[str, ...]], set[str]] = {}

    @staticmethod
    def _key(fact: Fact) -> tuple[str, tuple[str, ...]]:
        return fact.predicate, tuple(fact.arguments)

    def add_fact(self, fact: Fact, source: str = "asserted") -> bool:
        """Add a fact and source; return whether the fact itself was new."""
        if source not in FACT_SOURCES:
            raise ValueError(f"Unknown fact source: {source!r}.")
        if any(argument.startswith("?") for argument in fact.arguments):
            raise ValueError("KnowledgeBase stores ground facts only.")

        key = self._key(fact)
        is_new = key not in self._sources
        self._sources.setdefault(key, set()).add(source)
        return is_new

    def has_fact(self, fact: Fact) -> bool:
        """Return whether the exact predicate and arguments are stored."""
        return self._key(fact) in self._sources

    def facts_by_predicate(self, predicate: str) -> list[Fact]:
        """Return matching facts in deterministic argument order."""
        return [
            fact
            for fact in self.to_fact_list()
            if fact.predicate == predicate
        ]

    def to_fact_list(self) -> list[Fact]:
        """Return all unique facts in deterministic order."""
        return [
            Fact(predicate=predicate, arguments=list(arguments))
            for predicate, arguments in sorted(self._sources)
        ]

    def sources_for(self, fact: Fact) -> tuple[str, ...]:
        """Return the sorted source labels recorded for a fact."""
        return tuple(sorted(self._sources.get(self._key(fact), set())))
