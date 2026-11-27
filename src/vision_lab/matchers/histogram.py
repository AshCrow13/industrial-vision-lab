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

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        hist_q = cv2.calcHist([query_gray], [0], None, [64], [0, 256])
        hist_r = cv2.calcHist([ref_gray], [0], None, [64], [0, 256])
        cv2.normalize(hist_q, hist_q, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_r, hist_r, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        corr = float(cv2.compareHist(hist_q, hist_r, cv2.HISTCMP_CORREL))
        similarity = clamp01((corr + 1.0) / 2.0)
        return MatchResult(similarity=similarity, details={"hist_corr": round(corr, 4)})
