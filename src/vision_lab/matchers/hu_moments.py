import math

import cv2
import numpy as np

from vision_lab.inspection.classifier import classify_piece, extract_primary_contours
from vision_lab.matchers.base import BaseMatcher, clamp01
from vision_lab.matchers.registry import register_matcher
from vision_lab.types import MatchResult


@register_matcher
class HuMomentsMatcher(BaseMatcher):
    """Shape similarity via Hu moments, cavity weighting, and structural polarity."""

    name = "hu_moments"
    description = "Momentos invariantes de Hu (cv2.matchShapes) + consistencia Macho/Hembra"

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        q_cls = classify_piece(query_gray, query_mask)
        r_cls = classify_piece(ref_gray, ref_mask)

        q_outer, q_hole, _ = extract_primary_contours(query_mask)
        r_outer, r_hole, _ = extract_primary_contours(ref_mask)

        if q_outer is None or r_outer is None:
            return MatchResult(similarity=0.0, details={"shape_valid": 0})

        hu_outer = cv2.matchShapes(q_outer, r_outer, cv2.CONTOURS_MATCH_I1, 0.0)
        if (
            q_cls.piece_type == "Macho"
            and r_cls.piece_type == "Macho"
            and q_hole is not None
            and r_hole is not None
        ):
            hu_hole = cv2.matchShapes(q_hole, r_hole, cv2.CONTOURS_MATCH_I1, 0.0)
            hu_dist = 0.35 * hu_outer + 0.65 * hu_hole
        else:
            hu_dist = hu_outer

        hu_score = math.exp(-2.5 * hu_dist)
        q_white = cv2.countNonZero(query_mask) / float(query_mask.size)
        r_white = cv2.countNonZero(ref_mask) / float(ref_mask.size)
        area_factor = max(0.25, 1.0 - abs(q_white - r_white) * 1.5)
        raw_sim = clamp01(hu_score * area_factor)

        polarity_mismatch = (
            q_cls.piece_type in ("Macho", "Hembra")
            and r_cls.piece_type in ("Macho", "Hembra")
            and q_cls.piece_type != r_cls.piece_type
        )
        if polarity_mismatch:
            raw_sim *= 0.35

        return MatchResult(
            similarity=clamp01(raw_sim),
            details={
                "hu_dist": round(hu_dist, 4),
                "query_type": q_cls.piece_type,
                "ref_type": r_cls.piece_type,
            },
        )
