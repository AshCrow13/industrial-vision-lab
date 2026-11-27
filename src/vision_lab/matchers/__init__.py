from vision_lab.matchers import (  # noqa: F401
    histogram,
    hu_moments,
    hybrid,
    orb,
    sift,
    template,
)
from vision_lab.matchers.base import BaseMatcher
from vision_lab.matchers.registry import (
    get_matcher,
    list_matchers,
    register_matcher,
    registry_snapshot,
    resolve_matchers,
    restore_registry,
)

__all__ = [
    "BaseMatcher",
    "get_matcher",
    "list_matchers",
    "register_matcher",
    "registry_snapshot",
    "resolve_matchers",
    "restore_registry",
]
