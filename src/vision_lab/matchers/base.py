import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

from vision_lab.types import MatchResult, RankedCandidate, SampleItem


def clamp01(value: float) -> float:
    """Clamp a floating-point similarity score to [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def prep_feature_image(gray: np.ndarray, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """Normalize image resolution and apply mild smoothing before keypoint extraction."""
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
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

    @abstractmethod
    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        """Compare a query image/mask against a reference image/mask."""

    def rank(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        dataset: list[SampleItem],
    ) -> list[RankedCandidate]:
        """Rank all dataset samples against the query and record comparison latency."""
        candidates: list[RankedCandidate] = []
        for sample in dataset:
            start = time.perf_counter()
            res = self.compare(query_gray, query_mask, sample.gray, sample.mask)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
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
        candidates.sort(key=lambda item: item.similarity, reverse=True)
        return candidates
