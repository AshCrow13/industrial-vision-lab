from collections.abc import Callable

from vision_lab.matchers.base import BaseMatcher

_REGISTRY: dict[str, type[BaseMatcher]] = {}


def register_matcher(cls: type[BaseMatcher]) -> type[BaseMatcher]:
    """Decorator that registers a BaseMatcher subclass by its unique name."""
    if not cls.name or not cls.name.strip():
        raise ValueError(f"Matcher {cls.__name__} must define a non-empty 'name' attribute.")
    key = cls.name.strip().lower()
    if key in _REGISTRY:
        raise ValueError(f"Matcher '{key}' is already registered.")
    _REGISTRY[key] = cls
    return cls


def get_matcher(name: str) -> BaseMatcher:
    """Instantiate a registered matcher plugin by name."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Algoritmo '{name}' no registrado. Disponibles: {available}")
    return _REGISTRY[key]()


def list_matchers() -> list[tuple[str, str]]:
    """Return sorted (name, description) pairs for all registered matchers."""
    return [(key, _REGISTRY[key].description) for key in sorted(_REGISTRY)]


def resolve_matchers(selection: str | list[str]) -> list[BaseMatcher]:
    """Resolve 'all' or a comma-separated list of matcher names into instances."""
    if isinstance(selection, str):
        raw_tokens = [tok.strip().lower() for tok in selection.split(",") if tok.strip()]
    else:
        raw_tokens = [tok.strip().lower() for tok in selection if tok.strip()]
    raw_tokens = list(dict.fromkeys(raw_tokens))

    if not raw_tokens or "all" in raw_tokens:
        return [_REGISTRY[key]() for key in sorted(_REGISTRY)]

    return [get_matcher(token) for token in raw_tokens]


def registry_snapshot() -> dict[str, type[BaseMatcher]]:
    """Return a shallow copy of the current registry (useful in isolated tests)."""
    return dict(_REGISTRY)


def restore_registry(snapshot: dict[str, type[BaseMatcher]]) -> None:
    """Restore the matcher registry from a previously captured snapshot."""
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)


MatcherDecorator = Callable[[type[BaseMatcher]], type[BaseMatcher]]
