from collections import defaultdict

import numpy as np

from vision_lab.benchmark.perturbations import DEFAULT_SCENARIOS, apply_scenario
from vision_lab.matchers.base import BaseMatcher
from vision_lab.preprocessing import ThresholdMode, to_binary_mask
from vision_lab.types import AlgorithmSummary, BenchmarkCaseResult, SampleItem


def run_benchmark(
    dataset: list[SampleItem],
    matchers: list[BaseMatcher],
    scenarios: list[str] | None = None,
    seed: int = 42,
    threshold_mode: ThresholdMode = "auto",
) -> tuple[list[BenchmarkCaseResult], list[AlgorithmSummary]]:
    """Evaluate all matchers across all samples and perturbation scenarios."""
    if not dataset:
        raise ValueError("El dataset esta vacio; no se puede ejecutar el benchmark.")
    if not matchers:
        raise ValueError("Debe especificarse al menos un algoritmo para el benchmark.")

    active_scenarios = scenarios if scenarios is not None else list(DEFAULT_SCENARIOS)
    case_results: list[BenchmarkCaseResult] = []

    prepared_queries: list[tuple[str, SampleItem, np.ndarray, np.ndarray]] = []
    for s_idx, scenario in enumerate(active_scenarios):
        for q_idx, sample in enumerate(dataset):
            perturbed_gray = apply_scenario(sample.gray, scenario, seed=seed + s_idx * 100 + q_idx)
            perturbed_mask = to_binary_mask(perturbed_gray, mode=threshold_mode)
            prepared_queries.append((scenario, sample, perturbed_gray, perturbed_mask))

    summaries: list[AlgorithmSummary] = []

    for matcher in matchers:
        algo_cases: list[BenchmarkCaseResult] = []
        scenario_hits: dict[str, list[int]] = defaultdict(list)
        confusions: dict[str, int] = defaultdict(int)
        prepared_refs = matcher.prepare_dataset(dataset)

        for scenario, sample, q_gray, q_mask in prepared_queries:
            ranked = matcher.rank(q_gray, q_mask, dataset, prepared_refs=prepared_refs)
            top1 = ranked[0]
            top2_score = ranked[1].similarity if len(ranked) > 1 else 0.0
            if top1.similarity <= 0.0:
                predicted_name = "Sin coincidencia"
                is_correct = False
            else:
                predicted_name = top1.sample.name
                is_correct = predicted_name == sample.name
            margin = round(top1.similarity - top2_score, 4)
            total_latency = round(sum(c.latency_ms for c in ranked), 3)

            case = BenchmarkCaseResult(
                algorithm=matcher.name,
                scenario=scenario,
                query_name=sample.name,
                expected_name=sample.name,
                predicted_name=predicted_name,
                correct=is_correct,
                top1_score=top1.similarity,
                top2_score=top2_score,
                margin=margin,
                inliers=top1.inliers,
                latency_ms=total_latency,
            )
            algo_cases.append(case)
            case_results.append(case)
            scenario_hits[scenario].append(1 if is_correct else 0)
            if not is_correct:
                confusions[f"{sample.name} -> {predicted_name}"] += 1

        total = len(algo_cases)
        correct_count = sum(1 for c in algo_cases if c.correct)
        accuracy = round(correct_count / total, 4) if total > 0 else 0.0
        avg_margin = round(sum(c.margin for c in algo_cases) / total, 4) if total > 0 else 0.0
        avg_latency = (
            round(sum(c.latency_ms for c in algo_cases) / total, 3) if total > 0 else 0.0
        )
        scenario_accuracy = {
            sc: round(sum(vals) / len(vals), 4) for sc, vals in scenario_hits.items() if vals
        }

        summaries.append(
            AlgorithmSummary(
                algorithm=matcher.name,
                description=matcher.description,
                total_cases=total,
                correct_cases=correct_count,
                accuracy=accuracy,
                avg_margin=avg_margin,
                avg_latency_ms=avg_latency,
                scenario_accuracy=scenario_accuracy,
                confusion_pairs=dict(sorted(confusions.items())),
            )
        )

    summaries.sort(key=lambda item: (item.accuracy, item.avg_margin), reverse=True)
    return case_results, summaries
