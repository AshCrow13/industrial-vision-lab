from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

PieceType = Literal["Macho", "Hembra", "Indeterminado"]
BlobRole = Literal["primary_outer", "cavity", "secondary_feature", "spot_anomaly"]


@dataclass(frozen=True)
class SampleItem:
    """Dataset image sample paired with its grayscale image and binary mask."""

    name: str
    path: Path
    expected_type: PieceType
    gray: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class ClassificationResult:
    """Structural classification output for a part silhouette."""

    piece_type: PieceType
    confidence: float
    reason: str
    rectangularity: float
    hole_ratio: float
    white_area_pct: float


@dataclass(frozen=True)
class BlobInfo:
    """Geometric metrics for a single detected contour/blob."""

    index: int
    role: BlobRole
    area_px: float
    area_pct: float
    perimeter: float
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    circularity: float
    aspect_ratio: float


@dataclass(frozen=True)
class InspectionReport:
    """Combined structural classification and blob/spot inspection report."""

    width: int
    height: int
    classification: ClassificationResult
    blobs: list[BlobInfo]
    spot_count: int
    cavity_count: int
    total_blob_area_pct: float


@dataclass(frozen=True)
class MatchResult:
    """Pairwise comparison output from a matcher plugin."""

    similarity: float
    inliers: int = 0
    good_matches: int = 0
    details: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedCandidate:
    """Ranked dataset match entry with per-comparison timing."""

    sample: SampleItem
    similarity: float
    inliers: int
    good_matches: int
    latency_ms: float
    details: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkCaseResult:
    """Evaluation outcome for one (algorithm, scenario, query_sample) tuple."""

    algorithm: str
    scenario: str
    query_name: str
    expected_name: str
    predicted_name: str
    correct: bool
    top1_score: float
    top2_score: float
    margin: float
    inliers: int
    latency_ms: float


@dataclass(frozen=True)
class AlgorithmSummary:
    """Aggregated benchmark metrics for a single matcher algorithm."""

    algorithm: str
    description: str
    total_cases: int
    correct_cases: int
    accuracy: float
    avg_margin: float
    avg_latency_ms: float
    scenario_accuracy: dict[str, float]
    confusion_pairs: dict[str, int]
