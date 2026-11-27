import cv2
import numpy as np

from vision_lab.matchers.base import BaseMatcher, clamp01
from vision_lab.matchers.registry import register_matcher
from vision_lab.types import MatchResult


@register_matcher
class TemplateMatcher(BaseMatcher):
    """Normalized cross-correlation template matching (baseline from legacy app)."""

    name = "template"
    description = "Correlacion normalizada directa (cv2.matchTemplate TM_CCOEFF_NORMED)"

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        q_resized = cv2.resize(query_gray, (320, 240), interpolation=cv2.INTER_AREA)
        r_resized = cv2.resize(ref_gray, (320, 240), interpolation=cv2.INTER_AREA)
        corr = cv2.matchTemplate(q_resized, r_resized, cv2.TM_CCOEFF_NORMED)
        raw_score = float(corr[0, 0])
        similarity = clamp01((raw_score + 1.0) / 2.0)
        return MatchResult(similarity=similarity, details={"raw_ccoeff": round(raw_score, 4)})
