from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_lab.inspection.blobs import analyze_blobs, render_inspection_overlay
from vision_lab.inspection.classifier import classify_piece
from vision_lab.preprocessing import load_grayscale, to_binary_mask


@pytest.mark.parametrize(
    ("filename", "expected_type"),
    [
        ("EspadaHembra.jpg", "Hembra"),
        ("EspadaMacho.jpg", "Macho"),
        ("RodamientoHembra.jpg", "Hembra"),
        ("RodamientoMacho.jpg", "Macho"),
    ],
)
def test_classify_sample_pieces(sample_dir: Path, filename: str, expected_type: str) -> None:
    gray = load_grayscale(sample_dir / filename)
    mask = to_binary_mask(gray, mode="auto")
    result = classify_piece(gray, mask)

    assert result.piece_type == expected_type
    assert result.confidence >= 0.70


def test_dark_object_on_light_background_auto_inverts() -> None:
    rng = np.random.default_rng(7)
    bg = np.clip(225 + rng.normal(0, 6, (240, 320)), 180, 255).astype(np.uint8)
    pts = np.array([[160, 45], [75, 195], [245, 195]], dtype=np.int32)
    cv2.fillPoly(bg, [pts], 45)

    mask = to_binary_mask(bg, mode="auto")
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    assert (np.count_nonzero(border > 127) / border.size) < 0.10

    result = classify_piece(bg, mask)
    assert result.piece_type == "Hembra"


def test_blob_inspection_and_overlay(sample_dir: Path) -> None:
    gray = load_grayscale(sample_dir / "EspadaMacho.jpg")
    mask = to_binary_mask(gray, mode="auto")
    report = analyze_blobs(gray, mask)

    assert report.classification.piece_type == "Macho"
    assert report.cavity_count >= 1
    assert len(report.blobs) >= 2
    assert any(b.role == "primary_outer" for b in report.blobs)
    assert any(b.role == "cavity" for b in report.blobs)

    overlay = render_inspection_overlay(gray, report)
    assert overlay.shape == (gray.shape[0], gray.shape[1], 3)
    assert overlay.dtype == np.uint8


def test_blob_inspection_detects_synthetic_spot_anomaly() -> None:
    canvas = np.zeros((240, 320), dtype=np.uint8)
    pts = np.array([[160, 40], [100, 190], [220, 190]], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], 255)
    cv2.circle(canvas, (30, 30), 6, 255, -1)

    mask = to_binary_mask(canvas, mode="fixed")
    report = analyze_blobs(canvas, mask)
    assert report.spot_count >= 1
    assert any(b.role == "spot_anomaly" for b in report.blobs)
