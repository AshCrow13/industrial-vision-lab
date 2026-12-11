import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vision_lab.types import AlgorithmSummary, BenchmarkCaseResult


def _build_markdown_report(summaries: list[AlgorithmSummary]) -> str:
    scenarios = list(summaries[0].scenario_accuracy.keys()) if summaries else []

    lines: list[str] = [
        "# Reporte de Benchmark — Industrial Vision Lab",
        "",
        "## Ranking general de algoritmos",
        "",
        "| Algoritmo | Precision Top-1 | Aciertos | Margen promedio | Latencia por consulta (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for s in summaries:
        lines.append(
            f"| `{s.algorithm}` | {s.accuracy:.1%} | {s.correct_cases}/{s.total_cases} "
            f"| {s.avg_margin:+.3f} | {s.avg_latency_ms:.2f} ms |"
        )

    if scenarios:
        lines.extend(
            [
                "",
                "## Matriz de precision por escenario",
                "",
                "| Algoritmo | " + " | ".join(scenarios) + " |",
                "| :--- | " + " | ".join([":---:"] * len(scenarios)) + " |",
            ]
        )
        for s in summaries:
            cells = [f"{s.scenario_accuracy.get(sc, 0.0):.0%}" for sc in scenarios]
            lines.append(f"| `{s.algorithm}` | " + " | ".join(cells) + " |")

    confusions = [s for s in summaries if s.confusion_pairs]
    if confusions:
        lines.extend(["", "## Errores de clasificacion detectados", ""])
        for s in confusions:
            pairs = ", ".join(f"{pair} ({cnt})" for pair, cnt in s.confusion_pairs.items())
            lines.append(f"- **`{s.algorithm}`:** {pairs}")

    lines.append("")
    return "\n".join(lines)


def _plot_accuracy_chart(summaries: list[AlgorithmSummary], out_path: Path) -> None:
    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
        fig.patch.set_facecolor("#0b1120")
        ax.set_facecolor("#111827")

        algorithms = [s.algorithm for s in summaries]
        accuracies = [s.accuracy * 100.0 for s in summaries]
        y_pos = np.arange(len(algorithms))

        colors = [
            "#06b6d4" if acc >= 85 else "#f59e0b" if acc >= 60 else "#ef4444"
            for acc in accuracies
        ]
        bars = ax.barh(y_pos, accuracies, color=colors, height=0.58)
        ax.set_yticks(y_pos, labels=algorithms)
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xlabel("Precision Top-1 (%)")
        ax.set_title("Precision global por algoritmo (todas las perturbaciones)")
        ax.grid(axis="x", linestyle="--", alpha=0.25)

        for bar, acc in zip(bars, accuracies, strict=True):
            ax.text(
                bar.get_width() + 1.5,
                bar.get_y() + bar.get_height() / 2.0,
                f"{acc:.1f}%",
                va="center",
                fontsize=9,
                color="#f1f5f9",
            )

        fig.tight_layout()
        fig.savefig(out_path, facecolor=fig.get_facecolor())
        plt.close(fig)


def _plot_latency_chart(summaries: list[AlgorithmSummary], out_path: Path) -> None:
    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
        fig.patch.set_facecolor("#0b1120")
        ax.set_facecolor("#111827")

        ordered = sorted(summaries, key=lambda s: s.avg_latency_ms)
        algorithms = [s.algorithm for s in ordered]
        latencies = [s.avg_latency_ms for s in ordered]
        y_pos = np.arange(len(algorithms))

        bars = ax.barh(y_pos, latencies, color="#6366f1", height=0.58)
        ax.set_yticks(y_pos, labels=algorithms)
        ax.invert_yaxis()
        max_lat = max(latencies) if latencies else 1.0
        ax.set_xlim(0, max_lat * 1.22 if max_lat > 0 else 1.0)
        ax.set_xlabel("Latencia promedio por consulta contra catalogo (ms)")
        ax.set_title("Costo computacional por algoritmo")
        ax.grid(axis="x", linestyle="--", alpha=0.25)

        for bar, lat in zip(bars, latencies, strict=True):
            ax.text(
                bar.get_width() + (max_lat * 0.02 if max_lat > 0 else 0.05),
                bar.get_y() + bar.get_height() / 2.0,
                f"{lat:.2f} ms",
                va="center",
                fontsize=9,
                color="#f1f5f9",
            )

        fig.tight_layout()
        fig.savefig(out_path, facecolor=fig.get_facecolor())
        plt.close(fig)


def export_reports(
    results: list[BenchmarkCaseResult],
    summaries: list[AlgorithmSummary],
    output_dir: Path,
    generate_charts: bool = True,
) -> dict[str, Path]:
    """Write Markdown summary, CSV case rows, JSON metrics, and optional PNG charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    md_path = output_dir / "summary.md"
    md_path.write_text(_build_markdown_report(summaries), encoding="utf-8")
    artifacts["markdown"] = md_path

    csv_path = output_dir / "results.csv"
    fieldnames = [
        "algorithm",
        "scenario",
        "query_name",
        "expected_name",
        "predicted_name",
        "correct",
        "top1_score",
        "top2_score",
        "margin",
        "inliers",
        "latency_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))
    artifacts["csv"] = csv_path

    json_path = output_dir / "metrics.json"
    payload = {
        "summaries": [asdict(s) for s in summaries],
        "cases": [asdict(c) for c in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts["json"] = json_path

    if generate_charts and summaries:
        acc_path = output_dir / "benchmark_accuracy.png"
        lat_path = output_dir / "benchmark_latency.png"
        _plot_accuracy_chart(summaries, acc_path)
        _plot_latency_chart(summaries, lat_path)
        artifacts["accuracy_chart"] = acc_path
        artifacts["latency_chart"] = lat_path

    return artifacts
