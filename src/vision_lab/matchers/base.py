import math
import time
from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np

from vision_lab.types import MatchResult, RankedCandidate, SampleItem


def clamp01(value: float) -> float:
    """Clamp a floating-point similarity score to [0.0, 1.0]."""
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, val))


def letterbox_resize(gray: np.ndarray, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """Resize grayscale image preserving aspect ratio and centering on a black canvas."""
    target_w, target_h = size
    if gray.size == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8)

    h, w = gray.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def prep_feature_image(gray: np.ndarray, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """Normalize image resolution preserving aspect ratio and apply mild smoothing."""
    resized = letterbox_resize(gray, size=size)
    return cv2.GaussianBlur(resized, (3, 3), 0)


def compute_feature_ransac(
    kp_query: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    desc_query: np.ndarray | None,
    kp_ref: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    desc_ref: np.ndarray | None,
    matcher: cv2.BFMatcher,
    *,
    ratio: float = 0.75,
    reproj_threshold: float = 5.0,
) -> tuple[float, int, int]:
    """Run Lowe ratio filtering + RANSAC homography and return (score, inliers, good_matches)."""
    if desc_query is None or desc_ref is None or len(kp_query) < 4 or len(kp_ref) < 4:
        return 0.0, 0, 0

    raw_matches = matcher.knnMatch(desc_query, desc_ref, k=2)
    good_matches = [
        pair[0]
        for pair in raw_matches
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    good_count = len(good_matches)
    if good_count < 4:
        return 0.0, 0, good_count

    src_pts = np.float32([kp_query[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, reproj_threshold)
    inliers = int(np.sum(mask)) if mask is not None else 0
    if inliers < 4:
        return 0.0, inliers, good_count

    score = 0.6 * min(inliers / 12.0, 1.0) + 0.4 * (inliers / max(good_count, 1))
    return clamp01(score), inliers, good_count


class BaseMatcher(ABC):
    """Abstract base contract for pluggable visual similarity matchers."""

    name: str = ""
    description: str = ""

    def prepare(self, gray: np.ndarray, mask: np.ndarray) -> Any:
        """Precompute reusable per-image representation for ranking/benchmarking."""
        return (gray, mask)

    def prepare_dataset(self, dataset: list[SampleItem]) -> list[Any]:
        """Precompute representations for all reference samples in a dataset."""
        return [self.prepare(sample.gray, sample.mask) for sample in dataset]

    @abstractmethod
    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        """Compare a query image/mask against a reference image/mask."""

    def compare_prepared(self, query_feat: Any, ref_feat: Any) -> MatchResult:
        """Compare precomputed query and reference representations."""
        q_gray, q_mask = query_feat
        r_gray, r_mask = ref_feat
        return self.compare(q_gray, q_mask, r_gray, r_mask)

    def rank(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        dataset: list[SampleItem],
        prepared_refs: list[Any] | None = None,
    ) -> list[RankedCandidate]:
        """Rank all dataset samples against the query and record comparison latency."""
        if not dataset:
            return []
        if prepared_refs is not None and len(prepared_refs) != len(dataset):
            raise ValueError("prepared_refs debe tener la misma longitud que dataset.")

        q_start = time.perf_counter()
        q_feat = self.prepare(query_gray, query_mask)
        q_prep_ms = (time.perf_counter() - q_start) * 1000.0
        q_share_ms = q_prep_ms / len(dataset)

        candidates: list[RankedCandidate] = []
        for idx, sample in enumerate(dataset):
            start = time.perf_counter()
            r_feat = (
                prepared_refs[idx]
                if prepared_refs is not None
                else self.prepare(sample.gray, sample.mask)
            )
            res = self.compare_prepared(q_feat, r_feat)
            elapsed_ms = q_share_ms + (time.perf_counter() - start) * 1000.0
            candidates.append(
                RankedCandidate(
                    sample=sample,
                    similarity=round(clamp01(res.similarity), 4),
                    inliers=res.inliers,
                    good_matches=res.good_matches,
                    latency_ms=round(elapsed_ms, 3),
                    details=res.details,
                )
            )
        candidates.sort(
            key=lambda item: (item.similarity, item.inliers, item.good_matches),
            reverse=True,
        )
        return candidates
