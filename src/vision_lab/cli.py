import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from vision_lab.benchmark.perturbations import resolve_scenarios
from vision_lab.benchmark.reporting import export_reports
from vision_lab.benchmark.runner import run_benchmark
from vision_lab.inspection.blobs import analyze_blobs, render_inspection_overlay
from vision_lab.matchers import list_matchers, resolve_matchers
from vision_lab.preprocessing import (
    ThresholdMode,
    load_dataset,
    load_grayscale,
    save_image,
    to_binary_mask,
)


def _cmd_list_matchers() -> int:
    print("Algoritmos registrados en vision-lab:")
    for name, desc in list_matchers():
        print(f"  - {name:12s}: {desc}")
    return 0


def _cmd_inspect(image_path: Path, threshold_mode: ThresholdMode, output_path: Path | None) -> int:
    gray = load_grayscale(image_path)
    mask = to_binary_mask(gray, mode=threshold_mode)
    report = analyze_blobs(gray, mask)

    cls = report.classification
    print(f"Imagen: {image_path}")
    print(f"Dimensiones: {report.width}x{report.height} px")
    print(f"Clasificacion: {cls.piece_type} (confianza {cls.confidence:.0%}) — {cls.reason}")
    print(
        f"Metricas: area_blanca={cls.white_area_pct:.2f}% | "
        f"rectangularidad={cls.rectangularity:.3f} | "
        f"ratio_cavidad={cls.hole_ratio:.3f}"
    )
    print(
        f"Blobs detectados: {len(report.blobs)} | "
        f"Cavidades: {report.cavity_count} | "
        f"Manchas/anomalias: {report.spot_count}"
    )

    if report.blobs:
        print("\nDetalle de contornos principales:")
        for blob in report.blobs[:10]:
            print(
                f"  #{blob.index} [{blob.role:17s}] area={blob.area_px:7.1f}px "
                f"({blob.area_pct:5.2f}%) circ={blob.circularity:.3f} "
                f"centro={blob.centroid}"
            )

    if output_path is not None:
        overlay = render_inspection_overlay(gray, report)
        save_image(output_path, overlay)
        print(f"\nOverlay guardado en: {output_path}")

    return 0


def _resolve_dataset_dir(dataset_dir: Path) -> Path:
    """Resolve default 'data/samples' relative to the repository root if missing in CWD."""
    if dataset_dir == Path("data/samples") and not dataset_dir.exists():
        fallback = Path(__file__).resolve().parents[2] / "data" / "samples"
        if fallback.exists():
            return fallback
    return dataset_dir


def _cmd_compare(
    query_path: Path,
    dataset_dir: Path,
    matchers_arg: str,
    threshold_mode: ThresholdMode,
) -> int:
    dataset_dir = _resolve_dataset_dir(dataset_dir)
    dataset = load_dataset(dataset_dir, threshold_mode=threshold_mode)
    matchers = resolve_matchers(matchers_arg)

    q_gray = load_grayscale(query_path)
    q_mask = to_binary_mask(q_gray, mode=threshold_mode)

    print(f"Consulta: {query_path} (contra {len(dataset)} piezas en {dataset_dir})\n")
    for matcher in matchers:
        ranked = matcher.rank(q_gray, q_mask, dataset)
        top_line = " | ".join(
            f"{c.sample.name}: {c.similarity:.1%} (inl={c.inliers})" for c in ranked[:3]
        )
        total_ms = sum(c.latency_ms for c in ranked)
        print(f"[{matcher.name:10s}] {total_ms:6.2f} ms -> {top_line}")
    return 0


def _cmd_benchmark(
    dataset_dir: Path,
    matchers_arg: str,
    scenarios_arg: str,
    output_dir: Path,
    generate_charts: bool,
    seed: int,
    threshold_mode: ThresholdMode,
) -> int:
    dataset_dir = _resolve_dataset_dir(dataset_dir)
    dataset = load_dataset(dataset_dir, threshold_mode=threshold_mode)
    matchers = resolve_matchers(matchers_arg)
    scenarios = resolve_scenarios(scenarios_arg)

    results, summaries = run_benchmark(
        dataset=dataset,
        matchers=matchers,
        scenarios=scenarios,
        seed=seed,
        threshold_mode=threshold_mode,
    )
    artifacts = export_reports(
        results=results,
        summaries=summaries,
        output_dir=output_dir,
        generate_charts=generate_charts,
    )

    print(
        f"Benchmark completado: {len(matchers)} algoritmos x "
        f"{len(scenarios)} escenarios x {len(dataset)} piezas = {len(results)} evaluaciones\n"
    )
    print(f"{'Algoritmo':<12} {'Top-1':>8} {'Aciertos':>10} {'Margen':>9} {'Latencia':>12}")
    print("-" * 57)
    for s in summaries:
        print(
            f"{s.algorithm:<12} {s.accuracy:>7.1%} "
            f"{f'{s.correct_cases}/{s.total_cases}':>10} "
            f"{s.avg_margin:>+9.3f} {s.avg_latency_ms:>9.2f} ms"
        )

    print("\nReportes generados:")
    for kind, path in artifacts.items():
        print(f"  - {kind}: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for vision-lab."""
    parser = argparse.ArgumentParser(
        prog="vision-lab",
        description="Laboratorio modular y benchmark de vision artificial industrial.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-matchers", help="Lista los algoritmos de comparacion disponibles.")

    inspect_p = sub.add_parser(
        "inspect",
        help="Clasifica una pieza (Macho/Hembra) y analiza contornos y manchas.",
    )
    inspect_p.add_argument("image", type=Path, help="Ruta a la imagen a inspeccionar.")
    inspect_p.add_argument(
        "--threshold-mode",
        choices=["auto", "otsu", "adaptive", "fixed"],
        default="auto",
        help="Estrategia de umbralizacion binaria.",
    )
    inspect_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta opcional para guardar imagen con anotaciones de blobs.",
    )

    compare_p = sub.add_parser(
        "compare",
        help="Compara una imagen contra un dataset usando uno o varios algoritmos.",
    )
    compare_p.add_argument("query", type=Path, help="Imagen de consulta.")
    compare_p.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/samples"),
        help="Carpeta con imagenes de referencia.",
    )
    compare_p.add_argument(
        "--matchers",
        default="all",
        help="Algoritmos separados por coma o 'all'.",
    )
    compare_p.add_argument(
        "--threshold-mode",
        choices=["auto", "otsu", "adaptive", "fixed"],
        default="auto",
        help="Estrategia de umbralizacion binaria.",
    )

    bench_p = sub.add_parser(
        "benchmark",
        help="Ejecuta el benchmark completo con perturbaciones y genera reportes.",
    )
    bench_p.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/samples"),
        help="Carpeta con imagenes de referencia.",
    )
    bench_p.add_argument(
        "--matchers",
        default="all",
        help="Algoritmos separados por coma o 'all'.",
    )
    bench_p.add_argument(
        "--scenarios",
        default="all",
        help="Escenarios separados por coma o 'all'.",
    )
    bench_p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/latest"),
        help="Carpeta de salida para summary.md, results.csv, metrics.json y graficos.",
    )
    bench_p.add_argument(
        "--no-charts",
        action="store_true",
        help="Omite la generacion de graficos PNG.",
    )
    bench_p.add_argument("--seed", type=int, default=42, help="Semilla reproducible.")
    bench_p.add_argument(
        "--threshold-mode",
        choices=["auto", "otsu", "adaptive", "fixed"],
        default="auto",
        help="Estrategia de umbralizacion binaria.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the vision-lab CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "list-matchers":
            return _cmd_list_matchers()
        if args.command == "inspect":
            return _cmd_inspect(args.image, args.threshold_mode, args.output)
        if args.command == "compare":
            return _cmd_compare(args.query, args.dataset, args.matchers, args.threshold_mode)
        if args.command == "benchmark":
            return _cmd_benchmark(
                dataset_dir=args.dataset,
                matchers_arg=args.matchers,
                scenarios_arg=args.scenarios,
                output_dir=args.output_dir,
                generate_charts=not args.no_charts,
                seed=args.seed,
                threshold_mode=args.threshold_mode,
            )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Comando no soportado: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
