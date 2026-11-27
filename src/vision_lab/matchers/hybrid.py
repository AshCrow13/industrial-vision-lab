import numpy as np

from vision_lab.inspection.classifier import classify_piece
from vision_lab.matchers.base import BaseMatcher, clamp01
from vision_lab.matchers.hu_moments import HuMomentsMatcher
from vision_lab.matchers.registry import register_matcher
from vision_lab.matchers.sift import SiftRansacMatcher
from vision_lab.types import MatchResult


@register_matcher
class HybridSiftHuMatcher(BaseMatcher):
    """Hybrid matcher combining SIFT+RANSAC with Hu-moment shape & polarity checks."""

    name = "hybrid"
    description = "Motor hibrido SIFT+RANSAC + Momentos de Hu + penalizacion Macho/Hembra"

    def __init__(self) -> None:
        self._sift = SiftRansacMatcher()
        self._hu = HuMomentsMatcher()

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        sift_res = self._sift.compare(query_gray, query_mask, ref_gray, ref_mask)
        hu_res = self._hu.compare(query_gray, query_mask, ref_gray, ref_mask)

        q_cls = classify_piece(query_gray, query_mask)
        r_cls = classify_piece(ref_gray, ref_mask)

        if sift_res.inliers >= 6:
            raw_sim = 0.70 * sift_res.similarity + 0.30 * hu_res.similarity
            mode = "sift_ransac"
        else:
            raw_sim = max(sift_res.similarity, 0.90 * hu_res.similarity)
            mode = "hu_fallback"

        polarity_mismatch = (
            q_cls.piece_type in ("Macho", "Hembra")
            and r_cls.piece_type in ("Macho", "Hembra")
            and q_cls.piece_type != r_cls.piece_type
        )
        if polarity_mismatch:
            raw_sim *= 0.35

        return MatchResult(
            similarity=clamp01(raw_sim),
            inliers=sift_res.inliers,
            good_matches=sift_res.good_matches,
            details={
                "mode": mode,
                "sift_score": round(sift_res.similarity, 4),
                "hu_score": round(hu_res.similarity, 4),
            },
        )
