import math
from dataclasses import replace

import cv2
import numpy as np

from vision_lab.inspection.classifier import classify_from_contours, extract_primary_indices
from vision_lab.types import BlobInfo, BlobRole, InspectionReport


def _contour_depth(hier: np.ndarray, idx: int) -> int:
    """Return hierarchy nesting depth (0 for external, odd for holes, even>=2 for islands)."""
    depth = 0
    parent = int(hier[idx][3])
    while parent != -1:
        depth += 1
        parent = int(hier[parent][3])
    return depth


def analyze_blobs(
    gray: np.ndarray,
    binary_mask: np.ndarray,
    min_area_px: float = 15.0,
) -> InspectionReport:
    """Analyze contour hierarchy, cavities, and spot anomalies in a binary mask."""
    _ = gray
    height, width = binary_mask.shape[:2]
    total_area = float(height * width)

    contours, hierarchy = cv2.findContours(
        binary_mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    primary_outer_idx, primary_hole_idx, _ = extract_primary_indices(
        contours, hierarchy, total_area
    )
    outer_contour = contours[primary_outer_idx] if primary_outer_idx is not None else None
    hole_contour = contours[primary_hole_idx] if primary_hole_idx is not None else None
    classification = classify_from_contours(binary_mask, outer_contour, hole_contour)

    if not contours or hierarchy is None:
        return InspectionReport(
            width=width,
            height=height,
            classification=classification,
            blobs=[],
            spot_count=0,
            cavity_count=0,
            total_blob_area_pct=0.0,
        )

    hier = hierarchy[0]
    blobs: list[BlobInfo] = []
    spot_count = 0
    cavity_count = 0
    total_blob_area = 0.0

    for idx, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        if area < min_area_px:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        x, y, bw, bh = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        circularity = (4.0 * math.pi * area) / (perimeter**2) if perimeter > 0 else 0.0
        aspect_ratio = bw / float(bh) if bh > 0 else 0.0
        area_pct = (area / total_area) * 100.0 if total_area > 0 else 0.0
        depth = _contour_depth(hier, idx)

        role: BlobRole
        if depth == 0:
            if idx == primary_outer_idx:
                role = "primary_outer"
            elif area_pct < 1.5:
                role = "spot_anomaly"
                spot_count += 1
            else:
                role = "secondary_feature"
            total_blob_area += area
        elif depth % 2 == 1:
            if idx == primary_hole_idx or area_pct >= 1.0:
                role = "cavity"
                cavity_count += 1
            else:
                role = "spot_anomaly"
                spot_count += 1
        else:
            if area_pct >= 0.5:
                role = "secondary_feature"
            else:
                role = "spot_anomaly"
                spot_count += 1

        blobs.append(
            BlobInfo(
                index=0,
                role=role,
                area_px=round(area, 2),
                area_pct=round(area_pct, 2),
                perimeter=round(perimeter, 2),
                bbox=(int(x), int(y), int(bw), int(bh)),
                centroid=(round(cx, 1), round(cy, 1)),
                circularity=round(min(1.0, circularity), 4),
                aspect_ratio=round(aspect_ratio, 3),
            )
        )

    blobs.sort(key=lambda b: b.area_px, reverse=True)
    blobs = [replace(blob, index=i) for i, blob in enumerate(blobs)]
    total_blob_area_pct = (
        round((total_blob_area / total_area) * 100.0, 2) if total_area > 0 else 0.0
    )

    return InspectionReport(
        width=width,
        height=height,
        classification=classification,
        blobs=blobs,
        spot_count=spot_count,
        cavity_count=cavity_count,
        total_blob_area_pct=total_blob_area_pct,
    )


def render_inspection_overlay(gray: np.ndarray, report: InspectionReport) -> np.ndarray:
    """Render color-coded bounding boxes, centroids, and classification banner onto a BGR image."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    h, w = bgr.shape[:2]
    min_width = 360
    scale = 1.0
    if w > 0 and w < min_width:
        scale = min_width / float(w)
        new_w = max(min_width, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    role_colors: dict[BlobRole, tuple[int, int, int]] = {
        "primary_outer": (0, 220, 120),
        "cavity": (255, 180, 0),
        "secondary_feature": (200, 140, 255),
        "spot_anomaly": (0, 70, 255),
    }

    thickness = 2 if scale > 1.5 else 1
    radius = 4 if scale > 1.5 else 3
    for blob in report.blobs:
        color = role_colors[blob.role]
        x, y, bw, bh = blob.bbox
        sx = int(round(x * scale))
        sy = int(round(y * scale))
        sbw = max(1, int(round(bw * scale)))
        sbh = max(1, int(round(bh * scale)))
        cv2.rectangle(bgr, (sx, sy), (sx + sbw, sy + sbh), color, thickness)
        cx = int(round(blob.centroid[0] * scale))
        cy = int(round(blob.centroid[1] * scale))
        cv2.circle(bgr, (cx, cy), radius, color, -1)

    header = (
        f"{report.classification.piece_type} ({report.classification.confidence:.0%}) "
        f"| Blobs:{len(report.blobs)} Manchas:{report.spot_count}"
    )
    banner_h = 26
    bgr = cv2.copyMakeBorder(
        bgr,
        banner_h,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(18, 24, 38),
    )
    cv2.putText(
        bgr,
        header,
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    return bgr
