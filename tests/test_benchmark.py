import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vision_lab.benchmark.perturbations import apply_scenario, list_scenarios, resolve_scenarios
from vision_lab.benchmark.reporting import export_reports
from vision_lab.benchmark.runner import run_benchmark
from vision_lab.cli import main
from vision_lab.matchers import BaseMatcher, resolve_matchers
from vision_lab.preprocessing import load_dataset, load_grayscale
from vision_lab.types import MatchResult


def test_perturbations_are_deterministic(sample_dir: Path) -> None:
    gray = load_grayscale(sample_dir / "RodamientoMacho.jpg")
    for scenario in list_scenarios():
        out_a = apply_scenario(gray, scenario, seed=123)
        out_b = apply_scenario(gray, scenario, seed=123)
        assert out_a.dtype == np.uint8
        assert out_a.ndim == 2
        assert np.array_equal(out_a, out_b)


def test_run_benchmark_and_export_reports(sample_dir: Path, tmp_path: Path) -> None:
    dataset = load_dataset(sample_dir)
    matchers = resolve_matchers("template,sift,hybrid")
    scenarios = ["identity", "rot_90", "brightness_noise"]

    results, summaries = run_benchmark(dataset, matchers, scenarios=scenarios, seed=42)
    assert len(results) == len(matchers) * len(scenarios) * len(dataset)
    assert len(summaries) == len(matchers)

    artifacts = export_reports(results, summaries, tmp_path, generate_charts=True)
    expected_keys = {"markdown", "csv", "json", "accuracy_chart", "latency_chart"}
    assert set(artifacts.keys()) == expected_keys
    for path in artifacts.values():
        assert path.exists()
        assert path.stat().st_size > 0

    with artifacts["csv"].open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(results)

    metrics = json.loads(artifacts["json"].read_text(encoding="utf-8"))
    assert len(metrics["summaries"]) == len(matchers)
    assert len(metrics["cases"]) == len(results)


def test_cli_smoke_commands(sample_dir: Path, tmp_path: Path) -> None:
    assert main(["list-matchers"]) == 0

    overlay_path = tmp_path / "overlay.png"
    assert (
        main(
            [
                "inspect",
                str(sample_dir / "EspadaMacho.jpg"),
                "--output",
                str(overlay_path),
            ]
        )
        == 0
    )
    assert overlay_path.exists() and overlay_path.stat().st_size > 0

    assert (
        main(
            [
                "compare",
                str(sample_dir / "RodamientoHembra.jpg"),
                "--dataset",
                str(sample_dir),
                "--matchers",
                "sift,hybrid",
            ]
        )
        == 0
    )

    bench_dir = tmp_path / "bench_out"
    assert (
        main(
            [
                "benchmark",
                "--dataset",
                str(sample_dir),
                "--matchers",
                "template,hybrid",
                "--scenarios",
                "identity,rot_180",
                "--output-dir",
                str(bench_dir),
                "--no-charts",
            ]
        )
        == 0
    )
    assert (bench_dir / "summary.md").exists()
    assert (bench_dir / "results.csv").exists()
    assert (bench_dir / "metrics.json").exists()


def test_resolve_scenarios_unknown_raises() -> None:
    with pytest.raises(ValueError):
        resolve_scenarios("unknown_scenario")


def test_cli_returns_2_on_oserror(
    sample_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def _fail_save(_path: Path, _image: object) -> None:
        raise PermissionError("permiso denegado")

    monkeypatch.setattr("vision_lab.cli.save_image", _fail_save)
    code = main(
        [
            "inspect",
            str(sample_dir / "EspadaMacho.jpg"),
            "--output",
            str(tmp_path / "out.png"),
        ]
    )
    assert code == 2
    assert "permiso denegado" in capsys.readouterr().err


def test_cli_returns_2_on_invalid_inputs(sample_dir: Path, tmp_path: Path) -> None:
    assert main(["inspect", str(tmp_path / "missing.png")]) == 2
    assert (
        main(
            [
                "compare",
                str(sample_dir / "EspadaMacho.jpg"),
                "--dataset",
                str(sample_dir),
                "--matchers",
                "nonexistent",
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "benchmark",
                "--dataset",
                str(sample_dir),
                "--scenarios",
                "nonexistent",
                "--output-dir",
                str(tmp_path / "out"),
                "--no-charts",
            ]
        )
        == 2
    )


def test_zero_similarity_tie_is_not_counted_as_correct(sample_dir: Path) -> None:
    class ZeroMatcher(BaseMatcher):
        name = "zero_dummy"
        description = "Always returns 0.0"

        def compare(
            self,
            query_gray: np.ndarray,
            query_mask: np.ndarray,
            ref_gray: np.ndarray,
            ref_mask: np.ndarray,
        ) -> MatchResult:
            return MatchResult(similarity=0.0)

    dataset = load_dataset(sample_dir)
    cases, summaries = run_benchmark(dataset, [ZeroMatcher()], scenarios=["identity"])
    assert all(not c.correct for c in cases)
    assert all(c.predicted_name == "Sin coincidencia" for c in cases)
    assert summaries[0].accuracy == 0.0


def test_export_reports_does_not_mutate_matplotlib_rcparams(
    sample_dir: Path, tmp_path: Path
) -> None:
    before_facecolor = plt.rcParams["figure.facecolor"]
    dataset = load_dataset(sample_dir)
    results, summaries = run_benchmark(
        dataset, resolve_matchers("template"), scenarios=["identity"]
    )
    export_reports(results, summaries, tmp_path, generate_charts=True)
    assert plt.rcParams["figure.facecolor"] == before_facecolor
