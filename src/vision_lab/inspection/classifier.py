from collections.abc import Sequence

import cv2
import numpy as np

from vision_lab.types import ClassificationResult


def extract_primary_indices(
    contours: Sequence[np.ndarray],
    hierarchy: np.ndarray | None,
    total_area: float,
) -> tuple[int | None, int | None, list[int]]:
    """Return (outer_idx, hole_idx, significant_external_indices) from cv2.findContours output."""
    if not contours or hierarchy is None:
        return None, None, []

    min_sig_area = total_area * 0.005
    min_primary_area = total_area * 0.01

    hier = hierarchy[0]
    external_indices = [idx for idx, h in enumerate(hier) if h[3] == -1]
    significant_external_indices = [
        idx for idx in external_indices if cv2.contourArea(contours[idx]) >= min_sig_area
    ]

    valid_externals = [
        (idx, cv2.contourArea(contours[idx]))
        for idx in external_indices
        if cv2.contourArea(contours[idx]) >= min_primary_area
    ]
    if not valid_externals:
        return None, None, significant_external_indices

    outer_idx, _ = max(valid_externals, key=lambda item: item[1])

    child_indices = [idx for idx, h in enumerate(hier) if h[3] == outer_idx]
    hole_idx: int | None = None
    if child_indices:
        best_child_idx = max(child_indices, key=lambda idx: cv2.contourArea(contours[idx]))
        if cv2.contourArea(contours[best_child_idx]) > 0:
            hole_idx = best_child_idx

    return outer_idx, hole_idx, significant_external_indices


def extract_primary_contours(
    binary_mask: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, list[np.ndarray]]:
    """Return (outer_contour, hole_contour, significant_external_contours)."""
    contours, hierarchy = cv2.findContours(
        binary_mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    total_area = float(binary_mask.shape[0] * binary_mask.shape[1])
    outer_idx, hole_idx, sig_indices = extract_primary_indices(contours, hierarchy, total_area)
    outer_contour = contours[outer_idx] if outer_idx is not None else None
    hole_contour = contours[hole_idx] if hole_idx is not None else None
    significant_externals = [contours[idx] for idx in sig_indices]
    return outer_contour, hole_contour, significant_externals


def classify_from_contours(
    binary_mask: np.ndarray,
    outer_contour: np.ndarray | None,
    hole_contour: np.ndarray | None,
) -> ClassificationResult:
    """Classify a binary silhouette as Macho, Hembra, or Indeterminado from extracted contours."""
    total_pixels = float(binary_mask.size)
    white_pixels = float(cv2.countNonZero(binary_mask))
    white_area_pct = round((white_pixels / total_pixels) * 100.0, 2) if total_pixels else 0.0

    if outer_contour is None:
        return ClassificationResult(
            piece_type="Indeterminado",
            confidence=0.0,
            reason="No se detecto una geometria principal clara",
            rectangularity=0.0,
            hole_ratio=0.0,
            white_area_pct=white_area_pct,
        )

    outer_area = float(cv2.contourArea(outer_contour))
    (_, _), (rw, rh), _ = cv2.minAreaRect(outer_contour)
    rect_area = float(rw * rh)
    rectangularity = outer_area / rect_area if rect_area > 0 else 0.0

    hole_area = float(cv2.contourArea(hole_contour)) if hole_contour is not None else 0.0
    hole_ratio = hole_area / outer_area if outer_area > 0 else 0.0

    if rectangularity >= 0.80 and hole_ratio >= 0.08:
        confidence = round(min(0.98, 0.75 + 0.20 * rectangularity), 2)
        return ClassificationResult(
            piece_type="Macho",
            confidence=confidence,
            reason="Bloque rectangular con cavidad interior detectada",
            rectangularity=round(rectangularity, 4),
            hole_ratio=round(hole_ratio, 4),
            white_area_pct=white_area_pct,
        )

    if outer_area / total_pixels >= 0.02:
        confidence = round(min(0.95, 0.70 + 0.25 * (1.0 - min(rectangularity, 1.0))), 2)
        return ClassificationResult(
            piece_type="Hembra",
            confidence=confidence,
            reason="Silueta directa de pieza sin marco contenedor",
            rectangularity=round(rectangularity, 4),
            hole_ratio=round(hole_ratio, 4),
            white_area_pct=white_area_pct,
        )

    return ClassificationResult(
        piece_type="Indeterminado",
        confidence=0.0,
        reason="No se detecto una geometria principal clara",
        rectangularity=round(rectangularity, 4),
        hole_ratio=round(hole_ratio, 4),
        white_area_pct=white_area_pct,
    )


def classify_piece(gray: np.ndarray, binary_mask: np.ndarray) -> ClassificationResult:
    """Classify a binary silhouette as Macho, Hembra, or Indeterminado.

    Note: ``gray`` is accepted for API uniformity with inspection/matcher callers.
    """
    _ = gray
    outer_contour, hole_contour, _ = extract_primary_contours(binary_mask)
    return classify_from_contours(binary_mask, outer_contour, hole_contour)
