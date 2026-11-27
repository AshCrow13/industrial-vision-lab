import math

import cv2
import numpy as np

from vision_lab.inspection.classifier import classify_piece, extract_primary_contours
from vision_lab.types import BlobInfo, BlobRole, InspectionReport


def analyze_blobs(
    gray: np.ndarray,
    binary_mask: np.ndarray,
    min_area_px: float = 15.0,
) -> InspectionReport:
    """Analyze contour hierarchy, cavities, and spot anomalies in a binary mask."""
    height, width = binary_mask.shape[:2]
    total_area = float(height * width)
    classification = classify_piece(gray, binary_mask)

    contours, hierarchy = cv2.findContours(
        binary_mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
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

    primary_outer, primary_hole, _ = extract_primary_contours(binary_mask)
    primary_outer_area = float(cv2.contourArea(primary_outer)) if primary_outer is not None else 0.0
    primary_hole_area = float(cv2.contourArea(primary_hole)) if primary_hole is not None else 0.0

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
        parent_idx = int(hier[idx][3])

        role: BlobRole
        if (
            primary_outer is not None
            and parent_idx == -1
            and math.isclose(area, primary_outer_area, rel_tol=1e-4)
        ):
            role = "primary_outer"
        elif parent_idx != -1:
            if (
                primary_hole is not None
                and math.isclose(area, primary_hole_area, rel_tol=1e-4)
                or area_pct >= 1.0
            ):
                role = "cavity"
                cavity_count += 1
            else:
                role = "spot_anomaly"
                spot_count += 1
        elif area_pct < 1.5:
            role = "spot_anomaly"
            spot_count += 1
        else:
            role = "secondary_feature"

        if parent_idx == -1:
            total_blob_area += area

        blobs.append(
            BlobInfo(
                index=len(blobs),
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

    role_colors: dict[BlobRole, tuple[int, int, int]] = {
        "primary_outer": (0, 220, 120),
        "cavity": (255, 180, 0),
        "secondary_feature": (200, 140, 255),
        "spot_anomaly": (0, 70, 255),
    }

    for blob in report.blobs:
        color = role_colors[blob.role]
        x, y, bw, bh = blob.bbox
        cv2.rectangle(bgr, (x, y), (x + bw, y + bh), color, 1)
        cx, cy = int(round(blob.centroid[0])), int(round(blob.centroid[1]))
        cv2.circle(bgr, (cx, cy), 3, color, -1)

    header = (
        f"{report.classification.piece_type} ({report.classification.confidence:.0%}) "
        f"| Blobs:{len(report.blobs)} Manchas:{report.spot_count}"
    )
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 22), (18, 24, 38), -1)
    cv2.putText(
        bgr,
        header,
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    return bgr
