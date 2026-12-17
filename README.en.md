# Industrial Vision Lab (`industrial-vision-lab`)

**Language / Idioma:** [Español](README.md) | **English**

Modular laboratory and **reproducible industrial computer vision benchmark** in pure Python, built for experimenting with classical OpenCV algorithms, structural contour/blob analysis, and quantitative evaluation under controlled perturbations.

> **Ecosystem context:**
> - Experimental evolution of internship Python scripts (`Robot-imagen`), complementing the full-stack web portfolio project ([`visual-parts-catalog`](https://github.com/AshCrow13/visual-parts-catalog)).
> - Designed as an extensible testbed: new algorithms (e.g. ONNX, CLIP, or MobileNet embeddings) can be plugged in via `@register_matcher` without modifying the benchmark engine.

---

## Project Structure

```text
industrial-vision-lab/
├── data/samples/                  # 4 real mechanical parts from CIM Laboratory (UBB)
├── src/vision_lab/
│   ├── preprocessing.py           # Loading, thresholding (auto/otsu/adaptive/fixed), and dataset
│   ├── types.py                   # Typed models (dataclasses)
│   ├── inspection/
│   │   ├── classifier.py          # Structural Macho / Hembra / Indeterminado classifier
│   │   └── blobs.py               # Contour, cavity, blob analysis, and visual overlay
│   ├── matchers/
│   │   ├── base.py                # Abstract BaseMatcher contract + RANSAC helpers
│   │   ├── registry.py            # Plugin registry (@register_matcher)
│   │   ├── template.py            # Template Matching (TM_CCOEFF_NORMED)
│   │   ├── histogram.py           # Histogram correlation (64 bins)
│   │   ├── orb.py                 # ORB + Hamming + RANSAC
│   │   ├── sift.py                # SIFT + Lowe ratio + RANSAC
│   │   ├── hu_moments.py          # Hu invariant moments + polarity
│   │   └── hybrid.py              # Hybrid SIFT + Hu + polarity engine
│   ├── benchmark/
│   │   ├── perturbations.py       # 9 reproducible scenarios (rotation, scale, noise, occlusion)
│   │   ├── runner.py              # Cross-evaluation: algorithm × scenario × part
│   │   └── reporting.py           # Markdown, CSV, JSON, and PNG chart export
│   └── cli.py                     # `vision-lab` CLI
└── tests/                         # Automated Pytest suite
```

---

## Included Matchers

| Name | Class | Strategy |
| :--- | :--- | :--- |
| `template` | `TemplateMatcher` | Direct normalized correlation (`cv2.matchTemplate`) |
| `histogram` | `HistogramMatcher` | Global intensity histogram correlation (64 bins) |
| `orb` | `OrbRansacMatcher` | ORB binary keypoints + Hamming + RANSAC homography |
| `sift` | `SiftRansacMatcher` | SIFT features + Lowe's ratio test + RANSAC |
| `hu_moments` | `HuMomentsMatcher` | Hu Moments (`cv2.matchShapes`) + `Macho`/`Hembra` consistency |
| `hybrid` | `HybridSiftHuMatcher` | SIFT+RANSAC fusion with Hu fallback and polarity penalty |

---

## Quick Start (CLI)

### 1. Install dependencies with `uv`

```bash
uv sync
```

> **Alternative without `uv`:** you can install the package in editable mode with `pip install -e .` and run `vision-lab ...` directly.

### 2. Available commands

```bash
# List registered matchers
uv run vision-lab list-matchers

# Inspect geometry, classification, and blobs for a part (+ optional overlay)
uv run vision-lab inspect data/samples/EspadaMacho.jpg --output reports/overlay_espada.png

# Compare a query image against the dataset with all or selected matchers
uv run vision-lab compare data/samples/RodamientoHembra.jpg --matchers sift,orb,hybrid

# Run full benchmark and export reports (Markdown, CSV, JSON, and PNGs)
uv run vision-lab benchmark --output-dir reports/latest
```

Default perturbation scenarios: `identity`, `rot_20`, `rot_45_scale_85`, `rot_90`, `rot_180`, `scale_75`, `brightness_noise`, `gaussian_blur`, and `partial_occlusion`.

---

## Adding a New Algorithm (Plugin)

Subclass `BaseMatcher` and decorate it with `@register_matcher`:

```python
import numpy as np
from vision_lab.matchers import BaseMatcher, register_matcher
from vision_lab.types import MatchResult


@register_matcher
class CustomEmbeddingMatcher(BaseMatcher):
    name = "custom_emb"
    description = "Cosine similarity over custom embeddings"

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        # Your logic (e.g. ONNX Runtime, MobileNet, DINOv2, etc.)
        score = 0.0
        return MatchResult(similarity=score)
```

---

## Tests & Linter

```bash
uv run pytest -v
uv run ruff check src tests
```

---

## Benchmark Results

Full evaluation across **6 algorithms × 9 scenarios × 4 parts** (`216` total evaluations; see also [docs/benchmark_summary.md](docs/benchmark_summary.md)):

| Algorithm | Top-1 Accuracy | Hits | Mean Margin | Latency per Query (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid` | 100.0% | 36/36 | +0.536 | 17.98 ms |
| `hu_moments` | 97.2% | 35/36 | +0.720 | 0.04 ms |
| `orb` | 97.2% | 35/36 | +0.481 | 4.64 ms |
| `sift` | 97.2% | 35/36 | +0.395 | 18.26 ms |
| `template` | 80.6% | 29/36 | +0.168 | 3.13 ms |
| `histogram` | 52.8% | 19/36 | +0.002 | 0.04 ms |

### Accuracy & Latency Charts

![Top-1 Accuracy by Algorithm and Scenario](docs/assets/benchmark_accuracy.png)

![Average Query Latency](docs/assets/benchmark_latency.png)

### Structural Inspection Overlays

| `EspadaMacho.jpg` (Classification: `Macho`, 92%) | `RodamientoHembra.jpg` (Classification: `Hembra`, 78%) |
| :---: | :---: |
| ![EspadaMacho Overlay](docs/assets/overlay_espada_macho.png) | ![RodamientoHembra Overlay](docs/assets/overlay_rodamiento_hembra.png) |

---

## Ecosystem & License

- **Sister repository (web app):** [AshCrow13/visual-parts-catalog](https://github.com/AshCrow13/visual-parts-catalog)
- **License:** Distributed under the MIT License. See [LICENSE](LICENSE) for details.
