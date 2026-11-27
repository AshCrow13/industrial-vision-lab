from pathlib import Path

import numpy as np

from vision_lab.matchers import (
    BaseMatcher,
    get_matcher,
    list_matchers,
    register_matcher,
    registry_snapshot,
    resolve_matchers,
    restore_registry,
)
from vision_lab.preprocessing import load_dataset
from vision_lab.types import MatchResult


def test_builtin_matchers_are_registered() -> None:
    names = {name for name, _ in list_matchers()}
    assert names == {"histogram", "hu_moments", "hybrid", "orb", "sift", "template"}


def test_custom_plugin_registration_isolated() -> None:
    snap = registry_snapshot()
    try:

        @register_matcher
        class DummyCosineMatcher(BaseMatcher):
            name = "dummy_test"
            description = "Plugin de prueba"

            def compare(
                self,
                query_gray: np.ndarray,
                query_mask: np.ndarray,
                ref_gray: np.ndarray,
                ref_mask: np.ndarray,
            ) -> MatchResult:
                return MatchResult(similarity=0.5)

        inst = get_matcher("dummy_test")
        assert isinstance(inst, DummyCosineMatcher)
        blank = np.zeros((10, 10), dtype=np.uint8)
        res = inst.compare(blank, blank, blank, blank)
        assert res.similarity == 0.5
    finally:
        restore_registry(snap)


def test_all_matchers_achieve_exact_identity_top1(sample_dir: Path) -> None:
    dataset = load_dataset(sample_dir)
    matchers = resolve_matchers("all")

    for matcher in matchers:
        for sample in dataset:
            ranked = matcher.rank(sample.gray, sample.mask, dataset)
            assert len(ranked) == len(dataset)
            assert ranked[0].sample.name == sample.name
            for candidate in ranked:
                assert 0.0 <= candidate.similarity <= 1.0
                assert candidate.latency_ms >= 0.0


def test_feature_matchers_handle_blank_image_gracefully(sample_dir: Path) -> None:
    dataset = load_dataset(sample_dir)
    blank = np.zeros((240, 320), dtype=np.uint8)
    for name in ("orb", "sift", "hu_moments", "hybrid"):
        matcher = get_matcher(name)
        ranked = matcher.rank(blank, blank, dataset)
        assert len(ranked) == len(dataset)
        assert all(c.similarity == 0.0 for c in ranked)
