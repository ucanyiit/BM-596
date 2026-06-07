from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from ap_bm25.ap_parser import Topic, parse_topics
from ap_bm25.cli_paths import bm25_run_path, index_dir, topics_path
from ap_bm25.defaults import DEFAULT_B, DEFAULT_K1, DEFAULT_TOP_K
from ap_bm25.lucene_utils import (
    CONTENTS_FIELD,
    make_query_parser,
    open_lucene_searcher,
    run_lucene_query,
)
from ap_bm25.query_utils import default_run_tag, title_query
from ap_bm25.trec_run import write_trec_run


def run_search(
    index_dir: Path,
    topics: Dict[str, Topic],
    run_path: Path,
    top_k: int,
    k1: float,
    b: float,
    run_tag: str,
) -> dict:
    run_path.parent.mkdir(parents=True, exist_ok=True)
    lines_written = 0
    with open_lucene_searcher(index_dir, k1, b) as searcher:
        parser = make_query_parser(CONTENTS_FIELD)
        with run_path.open("w", encoding="utf-8") as out:
            for topic_id in sorted(topics, key=lambda value: int(value)):
                query_text = title_query(topics[topic_id])
                if not query_text:
                    continue
                results = run_lucene_query(searcher, parser, query_text, top_k)
                lines_written += write_trec_run(out, topic_id, results, run_tag)

    return {
        "backend": "pylucene",
        "index_dir": str(index_dir),
        "topics_count": len(topics),
        "top_k": top_k,
        "k1": k1,
        "b": b,
        "run_tag": run_tag,
        "run_path": str(run_path),
        "lines_written": lines_written,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BM25 retrieval on AP topics")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    current_index_dir = index_dir()
    current_run_path = bm25_run_path()
    topics = parse_topics(topics_path())
    run_tag = args.run_tag or default_run_tag(
        current_index_dir, args.k1, args.b, args.top_k
    )

    summary = run_search(
        index_dir=current_index_dir,
        topics=topics,
        run_path=current_run_path,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        run_tag=run_tag,
    )

    summary_path = args.summary_path or current_run_path.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
