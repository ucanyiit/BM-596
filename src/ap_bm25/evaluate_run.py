from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import ir_measures
from ir_measures import AP, NumRel, NumRet, P, R, nDCG

from ap_bm25.ap_parser import parse_qrels, parse_topics
from ap_bm25.cli_paths import artifacts_dir, bm25_run_path, qrels_path, topics_path


def _safe_float(value: float) -> float:
    return 0.0 if value != value else value


def _build_measure_maps(k_values: List[int]) -> tuple[list, dict, dict]:
    measures = [AP, NumRet, NumRel]
    per_topic_keys: dict = {AP: "ap", NumRet: "retrieved", NumRel: "relevant"}
    aggregate_keys: dict = {AP: "map"}

    for k in k_values:
        ndcg_k = nDCG@k
        p_k = P@k
        r_k = R@k
        measures.extend([ndcg_k, p_k, r_k])
        per_topic_keys[ndcg_k] = f"ndcg@{k}"
        per_topic_keys[p_k] = f"p@{k}"
        per_topic_keys[r_k] = f"recall@{k}"
        aggregate_keys[ndcg_k] = f"mean_ndcg@{k}"
        aggregate_keys[p_k] = f"mean_p@{k}"
        aggregate_keys[r_k] = f"mean_recall@{k}"

    return measures, per_topic_keys, aggregate_keys


def _filtered_qrels(qrels_path: Path, topic_ids: List[str]) -> dict[str, dict[str, int]]:
    all_qrels = parse_qrels(qrels_path)
    return {topic_id: all_qrels.get(topic_id, {}) for topic_id in topic_ids}


def evaluate_run_metrics(
    run_path: Path,
    topic_ids: List[str],
    k_values: List[int],
    evaluator: ir_measures.providers.Evaluator,
    per_topic_keys: dict,
    aggregate_keys: dict,
) -> dict:
    run = list(ir_measures.read_trec_run(str(run_path)))
    per_topic = {topic_id: {} for topic_id in topic_ids}

    aggregate_raw = evaluator.calc_aggregate(run)
    aggregate = {"map": 0.0}
    for measure, key in aggregate_keys.items():
        aggregate[key] = _safe_float(aggregate_raw[measure])

    for metric in evaluator.iter_calc(run):
        key = per_topic_keys.get(metric.measure)
        if key is None:
            continue
        value = metric.value
        if key in {"retrieved", "relevant"}:
            per_topic[metric.query_id][key] = int(value)
        else:
            per_topic[metric.query_id][key] = _safe_float(value)

    return {
        "topics_evaluated": len(topic_ids),
        "k_values": k_values,
        "aggregate": aggregate,
        "per_topic": per_topic,
    }


def write_summary_txt(results: dict, output_path: Path) -> None:
    agg = results["aggregate"]
    lines = [
        f"Topics evaluated: {results['topics_evaluated']}",
        f"MAP: {agg.get('map', 0.0):.6f}",
    ]
    for k in results["k_values"]:
        lines.append(f"mean_NDCG@{k}: {agg.get(f'mean_ndcg@{k}', 0.0):.6f}")
        lines.append(f"mean_P@{k}: {agg.get(f'mean_p@{k}', 0.0):.6f}")
        lines.append(f"mean_Recall@{k}: {agg.get(f'mean_recall@{k}', 0.0):.6f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TREC run for AP topics")
    parser.add_argument("--k-values", nargs="+", type=int, default=[10, 100, 1000])
    parser.add_argument(
        "--run-path",
        type=Path,
        nargs="+",
        default=None,
        help="One or more TREC run files to evaluate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    current_run_paths = args.run_path or [bm25_run_path()]
    current_qrels_path = qrels_path()
    current_topics_path = topics_path()
    current_output_dir = artifacts_dir() / "eval"

    topics = parse_topics(current_topics_path)
    topic_ids = sorted(topics.keys(), key=lambda value: int(value))
    qrels = _filtered_qrels(current_qrels_path, topic_ids)
    measures, per_topic_keys, aggregate_keys = _build_measure_maps(args.k_values)
    evaluator = ir_measures.evaluator(measures, qrels)

    results_by_run: dict[str, dict] = {}
    for run_path in current_run_paths:
        if not run_path.exists():
            raise SystemExit(
                f"Run file not found at {run_path}. "
                "Generate it first with `python -m ap_bm25.search_topics` "
                "or pass `--run-path` to an existing TREC run file."
            )

        results = evaluate_run_metrics(
            run_path,
            topic_ids,
            args.k_values,
            evaluator,
            per_topic_keys,
            aggregate_keys,
        )
        run_key = run_path.stem
        results_by_run[run_key] = results

        current_output_dir.mkdir(parents=True, exist_ok=True)
        (current_output_dir / f"{run_key}_metrics.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        write_summary_txt(results, current_output_dir / f"{run_key}_summary.txt")

    if len(results_by_run) == 1:
        only_results = next(iter(results_by_run.values()))
        print(json.dumps(only_results["aggregate"], indent=2))
    else:
        comparison = {
            run_key: results["aggregate"] for run_key, results in results_by_run.items()
        }
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
