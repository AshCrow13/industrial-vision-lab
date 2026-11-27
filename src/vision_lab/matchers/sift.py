import cv2
import numpy as np

from vision_lab.matchers.base import BaseMatcher, compute_feature_ransac, prep_feature_image
from vision_lab.matchers.registry import register_matcher
from vision_lab.types import MatchResult


@register_matcher
class SiftRansacMatcher(BaseMatcher):
    """Scale/rotation-invariant matching using SIFT + Lowe ratio + RANSAC homography."""

    name = "sift"
    description = "Caracteristicas SIFT + Lowe ratio + homografia RANSAC"

    def __init__(self) -> None:
        self._sift = cv2.SIFT_create()
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        q_img = prep_feature_image(query_gray)
        r_img = prep_feature_image(ref_gray)
        kp_q, desc_q = self._sift.detectAndCompute(q_img, None)
        kp_r, desc_r = self._sift.detectAndCompute(r_img, None)

        score, inliers, good_matches = compute_feature_ransac(
            kp_q,
            desc_q,
            kp_r,
            desc_r,
            self._matcher,
        )
        return MatchResult(
            similarity=score,
            inliers=inliers,
            good_matches=good_matches,
            details={"kp_query": len(kp_q), "kp_ref": len(kp_r)},
        )
