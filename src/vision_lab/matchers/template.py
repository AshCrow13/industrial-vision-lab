import cv2
import numpy as np

from vision_lab.matchers.base import BaseMatcher, clamp01, letterbox_resize
from vision_lab.matchers.registry import register_matcher
from vision_lab.types import MatchResult


@register_matcher
class TemplateMatcher(BaseMatcher):
    """Normalized cross-correlation template matching (baseline from legacy app)."""

    name = "template"
    description = "Correlacion normalizada directa (cv2.matchTemplate TM_CCOEFF_NORMED)"

    def prepare(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        _ = mask
        return letterbox_resize(gray, (320, 240))

    def compare_prepared(self, query_feat: np.ndarray, ref_feat: np.ndarray) -> MatchResult:
        if (
            query_feat.size == 0
            or ref_feat.size == 0
            or float(np.std(query_feat)) < 1e-6
            or float(np.std(ref_feat)) < 1e-6
        ):
            return MatchResult(similarity=0.0, details={"raw_ccoeff": 0.0})
        corr = cv2.matchTemplate(query_feat, ref_feat, cv2.TM_CCOEFF_NORMED)
        raw_score = float(corr[0, 0])
        similarity = clamp01((raw_score + 1.0) / 2.0)
        return MatchResult(similarity=similarity, details={"raw_ccoeff": round(raw_score, 4)})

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
