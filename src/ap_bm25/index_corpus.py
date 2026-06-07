from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from time import time

from ap_bm25.ap_parser import parse_ap_collection
from ap_bm25.cli_paths import coll_dir, index_dir
from ap_bm25.defaults import DEFAULT_B, DEFAULT_K1
from ap_bm25.lucene_utils import (
    CONTENTS_FIELD,
    DOCNO_FIELD,
    ensure_lucene_vm,
    open_lucene_index_writer,
)


def build_index(coll_dir: Path, index_dir: Path, include_head: bool) -> dict:
    docs_iter, stats = parse_ap_collection(coll_dir)

    started = time()
    if index_dir.exists():
        shutil.rmtree(index_dir)
    ensure_lucene_vm()
    from org.apache.lucene.document import Document, Field, StringField, TextField  # type: ignore

    writer = open_lucene_index_writer(index_dir, DEFAULT_K1, DEFAULT_B)

    indexed_count = 0
    for ap_doc in docs_iter:
        text = ap_doc.combined_text if include_head else ap_doc.text
        if not text.strip():
            continue
        lucene_doc = Document()
        lucene_doc.add(StringField(DOCNO_FIELD, ap_doc.docno, Field.Store.YES))
        lucene_doc.add(TextField(CONTENTS_FIELD, text, Field.Store.NO))
        writer.addDocument(lucene_doc)
        indexed_count += 1

    writer.commit()
    writer.close()

    elapsed_sec = time() - started
    return {
        "backend": "pylucene",
        "coll_dir": str(coll_dir),
        "index_dir": str(index_dir),
        "include_head": include_head,
        "files_seen": stats.files_seen,
        "docs_parsed": stats.docs_parsed,
        "docs_skipped": stats.docs_skipped,
        "docs_indexed": indexed_count,
        "elapsed_sec": round(elapsed_sec, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build AP88 index with pyLucene")
    parser.add_argument("--include-head", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    current_coll_dir = coll_dir()
    current_index_dir = index_dir()
    summary = build_index(current_coll_dir, current_index_dir, args.include_head)

    summary_path = args.summary_path or current_index_dir / "index_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
