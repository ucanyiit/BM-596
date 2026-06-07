from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from typing import Dict, Literal

from ap_bm25.ap_parser import Topic, parse_topics
from ap_bm25.cli_paths import (
    coll_dir,
    index_dir,
    llm_run_path_for_model,
    rocchio_run_path,
    topics_path,
)
from ap_bm25.defaults import DEFAULT_B, DEFAULT_K1, DEFAULT_TOP_K
from ap_bm25.llm_feedback import LLMFeedbackConfig
from ap_bm25.ollama_utils import ensure_ollama_models_ready
from ap_bm25.lucene_utils import (
    CONTENTS_FIELD,
    index_include_head,
    make_query_parser,
    open_lucene_searcher,
)
from ap_bm25.query_utils import default_run_tag, load_doc_tokens, title_query
from ap_bm25.reformulation import reformulate_and_search_lucene
from ap_bm25.rocchio import compute_df
from ap_bm25.trec_run import write_trec_run


def run_rocchio_search(
    index_dir: Path,
    topics: Dict[str, Topic],
    run_path: Path,
    coll_dir: Path,
    top_k: int,
    k1: float,
    b: float,
    feedback_type: Literal["prf", "llm"] = "prf",
    top_k_feedback: int = 5,
    run_tag: str | None = None,
    llm_config: LLMFeedbackConfig | None = None,
) -> dict:
    if run_tag is None:
        llm_model = llm_config.model if feedback_type == "llm" and llm_config else None
        run_tag = default_run_tag(
            index_dir,
            k1,
            b,
            top_k,
            feedback_type=feedback_type,
            top_k_feedback=top_k_feedback,
            llm_model=llm_model,
        )

    include_head = index_include_head(index_dir)
    doc_tokens = load_doc_tokens(coll_dir, include_head=include_head)
    df = compute_df(doc_tokens)
    num_total_docs = len(doc_tokens)

    run_path.parent.mkdir(parents=True, exist_ok=True)
    lines_written = 0

    with open_lucene_searcher(index_dir, k1, b) as searcher:
        parser = make_query_parser(CONTENTS_FIELD)
        with run_path.open("w", encoding="utf-8") as out:
            for topic_id in sorted(topics, key=lambda value: int(value)):
                query_text = title_query(topics[topic_id])
                if not query_text:
                    continue

                reformulated_query, rocchio_results = reformulate_and_search_lucene(
                    searcher,
                    parser,
                    doc_tokens,
                    df,
                    num_total_docs,
                    query_text,
                    top_k,
                    top_k_feedback,
                    feedback_type,
                    llm_config,
                    initial_k=top_k * 2,
                )

                if not reformulated_query.strip():
                    continue

                lines_written += write_trec_run(out, topic_id, rocchio_results, run_tag)

    return {
        "backend": "pylucene",
        "index_dir": str(index_dir),
        "topics_count": len(topics),
        "top_k": top_k,
        "k1": k1,
        "b": b,
        "feedback_type": feedback_type,
        "top_k_feedback": top_k_feedback,
        "llm_model": llm_config.model if feedback_type == "llm" and llm_config else None,
        "run_tag": run_tag,
        "run_path": str(run_path),
        "lines_written": lines_written,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run BM25 retrieval with Rocchio relevance feedback"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of documents to retrieve",
    )
    parser.add_argument(
        "--k1",
        type=float,
        default=DEFAULT_K1,
        help="BM25 k1 parameter",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=DEFAULT_B,
        help="BM25 b parameter",
    )
    parser.add_argument(
        "--feedback-type",
        choices=["prf", "llm"],
        default="prf",
        help="Relevance feedback type: prf (pseudo) or llm",
    )
    parser.add_argument(
        "--top-k-feedback",
        type=int,
        default=5,
        help="Number of top documents to use for pseudo-relevance feedback",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional run tag; auto-generated if omitted",
    )

    args = parser.parse_args()
    load_dotenv()

    current_index_dir = index_dir()
    current_coll_dir = coll_dir()
    topics = parse_topics(topics_path())

    if args.feedback_type == "llm":
        registry = LLMFeedbackConfig.web_model_registry()
        ollama_configs = [config for config in registry.values() if config.is_ollama]
        if ollama_configs:
            ensure_ollama_models_ready(ollama_configs)

        results = []
        for model_id in LLMFeedbackConfig.web_model_list():
            llm_config = registry[model_id]
            results.append(
                run_rocchio_search(
                    current_index_dir,
                    topics,
                    llm_run_path_for_model(model_id),
                    current_coll_dir,
                    args.top_k,
                    args.k1,
                    args.b,
                    args.feedback_type,
                    args.top_k_feedback,
                    args.run_tag,
                    llm_config=llm_config,
                )
            )
        print(json.dumps(results, indent=2))
        return

    result = run_rocchio_search(
        current_index_dir,
        topics,
        rocchio_run_path(),
        current_coll_dir,
        args.top_k,
        args.k1,
        args.b,
        args.feedback_type,
        args.top_k_feedback,
        args.run_tag,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
