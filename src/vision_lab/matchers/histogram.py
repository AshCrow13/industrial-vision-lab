import cv2
import numpy as np

from vision_lab.matchers.base import BaseMatcher, clamp01
from vision_lab.matchers.registry import register_matcher
from vision_lab.types import MatchResult


@register_matcher
class HistogramMatcher(BaseMatcher):
    """Global 64-bin grayscale histogram correlation."""

    name = "histogram"
    description = "Correlacion de histogramas de intensidad en 64 bins (cv2.compareHist)"

    def prepare(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        _ = mask
        if gray.size == 0 or float(np.std(gray)) < 1e-6:
            return None
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return hist

    def compare_prepared(
        self,
        query_feat: np.ndarray | None,
        ref_feat: np.ndarray | None,
    ) -> MatchResult:
        if query_feat is None or ref_feat is None:
            return MatchResult(similarity=0.0, details={"hist_corr": 0.0})
        corr = float(cv2.compareHist(query_feat, ref_feat, cv2.HISTCMP_CORREL))
        similarity = clamp01((corr + 1.0) / 2.0)
        return MatchResult(similarity=similarity, details={"hist_corr": round(corr, 4)})

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        return self.compare_prepared(
            self.prepare(query_gray, query_mask),
            self.prepare(ref_gray, ref_mask),
        )
