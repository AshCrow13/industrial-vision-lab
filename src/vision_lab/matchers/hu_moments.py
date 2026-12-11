import math

import cv2
import numpy as np

from vision_lab.inspection.classifier import classify_from_contours, extract_primary_indices
from vision_lab.matchers.base import BaseMatcher, clamp01
from vision_lab.matchers.registry import register_matcher
from vision_lab.types import ClassificationResult, MatchResult

HuFeature = tuple[ClassificationResult, np.ndarray | None, np.ndarray | None, float]


@register_matcher
class HuMomentsMatcher(BaseMatcher):
    """Shape similarity via Hu moments, cavity weighting, and structural polarity."""

    name = "hu_moments"
    description = "Momentos invariantes de Hu (cv2.matchShapes) + consistencia Macho/Hembra"

    def prepare(self, gray: np.ndarray, mask: np.ndarray) -> HuFeature:
        _ = gray
        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        total_area = float(mask.shape[0] * mask.shape[1]) if mask.size else 0.0
        outer_idx, hole_idx, _ = extract_primary_indices(contours, hierarchy, total_area)
        outer = contours[outer_idx] if outer_idx is not None else None
        hole = contours[hole_idx] if hole_idx is not None else None
        cls = classify_from_contours(mask, outer, hole)
        white_ratio = cv2.countNonZero(mask) / float(mask.size) if mask.size else 0.0
        return cls, outer, hole, white_ratio

    def compare_prepared(self, query_feat: HuFeature, ref_feat: HuFeature) -> MatchResult:
        q_cls, q_outer, q_hole, q_white = query_feat
        r_cls, r_outer, r_hole, r_white = ref_feat

        if q_outer is None or r_outer is None:
            return MatchResult(
                similarity=0.0,
                details={
                    "shape_valid": 0,
                    "query_type": q_cls.piece_type,
                    "ref_type": r_cls.piece_type,
                },
            )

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
