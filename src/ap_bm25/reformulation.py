from __future__ import annotations

from typing import Callable, Dict, List, Literal, Tuple

from ap_bm25.llm_feedback import LLMFeedbackConfig, llm_relevance_feedback
from ap_bm25.lucene_utils import run_lucene_query, weighted_terms_to_query_string
from ap_bm25.rocchio import pseudo_relevance_feedback


def reformulate_and_search(
    lucene_search: Callable[..., List[Tuple[str, float]]],
    doc_tokens: Dict[str, List[str]],
    df: Dict[str, int],
    n_docs: int,
    query: str,
    top_k: int,
    feedback_k: int,
    mode: Literal["prf", "llm"],
    llm_config: LLMFeedbackConfig | None = None,
    *,
    initial_k: int | None = None,
) -> Tuple[str, List[Tuple[str, float]]]:
    initial_k = initial_k if initial_k is not None else max(top_k, feedback_k * 2)
    initial_results = lucene_search(query, initial_k)

    if mode == "prf":
        weighted_terms = pseudo_relevance_feedback(
            doc_tokens,
            query,
            initial_results,
            df,
            n_docs,
            top_k_feedback=feedback_k,
        )
        reformulated_query = weighted_terms_to_query_string(weighted_terms)
    elif mode == "llm":
        reformulated_query = llm_relevance_feedback(
            doc_tokens,
            query,
            initial_results,
            df,
            n_docs,
            top_k_feedback=feedback_k,
            config=llm_config,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not reformulated_query.strip():
        return reformulated_query, []

    results = lucene_search(reformulated_query, top_k, escape=False)
    return reformulated_query, results


def reformulate_and_search_lucene(
    searcher,
    parser,
    doc_tokens: Dict[str, List[str]],
    df: Dict[str, int],
    n_docs: int,
    query: str,
    top_k: int,
    feedback_k: int,
    mode: Literal["prf", "llm"],
    llm_config: LLMFeedbackConfig | None = None,
    *,
    initial_k: int | None = None,
) -> Tuple[str, List[Tuple[str, float]]]:
    def lucene_search(query_text: str, k: int, escape: bool = True) -> List[Tuple[str, float]]:
        return run_lucene_query(searcher, parser, query_text, k, escape=escape)

    return reformulate_and_search(
        lucene_search,
        doc_tokens,
        df,
        n_docs,
        query,
        top_k,
        feedback_k,
        mode,
        llm_config,
        initial_k=initial_k,
    )
