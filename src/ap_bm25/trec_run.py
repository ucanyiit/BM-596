from __future__ import annotations

from typing import IO, List, Tuple


def write_trec_run(
    out: IO[str],
    topic_id: str,
    results: List[Tuple[str, float]],
    run_tag: str,
) -> int:
    lines_written = 0
    for rank, (docno, score) in enumerate(results, start=1):
        out.write(f"{topic_id} Q0 {docno} {rank} {score:.6f} {run_tag}\n")
        lines_written += 1
    return lines_written
