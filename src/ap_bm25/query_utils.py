from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Literal

from ap_bm25.ap_parser import APDocument, Topic, parse_ap_collection
from ap_bm25.lucene_utils import normalize_query_text
from ap_bm25.rocchio import tokenize


def title_query(topic: Topic) -> str:
    return normalize_query_text(topic.title)


def default_run_tag(
    index_dir: Path,
    k1: float,
    b: float,
    top_k: int,
    *,
    feedback_type: Literal["prf", "llm"] | None = None,
    top_k_feedback: int = 5,
    llm_model: str | None = None,
) -> str:
    if feedback_type is None:
        payload = f"{index_dir}|{k1}|{b}|{top_k}|title-only"
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
        return f"bm25_title_{digest}"

    model_part = f"|{llm_model}" if llm_model else ""
    payload = (
        f"{index_dir}|{k1}|{b}|{top_k}|{feedback_type}|{top_k_feedback}|title-only{model_part}"
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
    suffix = f"_{llm_model.replace(':', '_').replace('/', '_')}" if llm_model else ""
    return f"bm25_rocchio_{feedback_type}{suffix}_{digest}"


def load_doc_tokens(coll_dir: Path, include_head: bool) -> Dict[str, List[str]]:
    doc_tokens: Dict[str, List[str]] = {}
    docs_iter, _ = parse_ap_collection(coll_dir)
    for doc in docs_iter:
        text = doc.combined_text if include_head else doc.text
        if not text.strip():
            continue
        doc_tokens[doc.docno] = tokenize(text)
    return doc_tokens


def load_doc_tokens_from_documents(
    documents: Dict[str, APDocument],
    *,
    include_head: bool,
) -> Dict[str, List[str]]:
    doc_tokens: Dict[str, List[str]] = {}
    for docno, document in documents.items():
        text = document.combined_text if include_head else document.text
        if not text.strip():
            continue
        doc_tokens[docno] = tokenize(text)
    return doc_tokens
