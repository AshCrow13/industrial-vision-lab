import numpy as np

from vision_lab.matchers.base import BaseMatcher, clamp01
from vision_lab.matchers.hu_moments import HuFeature, HuMomentsMatcher
from vision_lab.matchers.registry import register_matcher
from vision_lab.matchers.sift import FeatureTuple, SiftRansacMatcher
from vision_lab.types import MatchResult

HybridFeature = tuple[FeatureTuple, HuFeature]


@register_matcher
class HybridSiftHuMatcher(BaseMatcher):
    """Hybrid matcher combining SIFT+RANSAC with Hu-moment shape & polarity checks."""

    name = "hybrid"
    description = "Motor hibrido SIFT+RANSAC + Momentos de Hu + penalizacion Macho/Hembra"

    def __init__(self) -> None:
        self._sift = SiftRansacMatcher()
        self._hu = HuMomentsMatcher()

    def prepare(self, gray: np.ndarray, mask: np.ndarray) -> HybridFeature:
        return self._sift.prepare(gray, mask), self._hu.prepare(gray, mask)

    def compare_prepared(self, query_feat: HybridFeature, ref_feat: HybridFeature) -> MatchResult:
        q_sift, q_hu = query_feat
        r_sift, r_hu = ref_feat

        sift_res = self._sift.compare_prepared(q_sift, r_sift)
        hu_res = self._hu.compare_prepared(q_hu, r_hu)

        q_type = str(hu_res.details.get("query_type", "Indeterminado"))
        r_type = str(hu_res.details.get("ref_type", "Indeterminado"))
        polarity_mismatch = (
            q_type in ("Macho", "Hembra")
            and r_type in ("Macho", "Hembra")
            and q_type != r_type
        )

        # HuMomentsMatcher already applies the 0.35 polarity penalty to hu_res.similarity.
        # Avoid double-penalizing hu_res, and trust strong local SIFT consensus under occlusion.
        if sift_res.inliers >= 20:
            raw_sim = 0.85 * sift_res.similarity + 0.15 * hu_res.similarity
            mode = "sift_strong"
        elif sift_res.inliers >= 6:
            sift_adj = sift_res.similarity * (0.35 if polarity_mismatch else 1.0)
            raw_sim = 0.70 * sift_adj + 0.30 * hu_res.similarity
            mode = "sift_ransac"
        else:
            sift_adj = sift_res.similarity * (0.35 if polarity_mismatch else 1.0)
            raw_sim = max(sift_adj, 0.90 * hu_res.similarity)
            mode = "hu_fallback"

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
