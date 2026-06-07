from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "few",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "upon",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def is_stopword(term: str) -> bool:
    return term.lower() in ENGLISH_STOPWORDS


STOPWORDS_FOR_PROMPT = ", ".join(sorted(ENGLISH_STOPWORDS))


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def filter_tokens(tokens: Iterable[str]) -> List[str]:
    filtered: List[str] = []
    for token in tokens:
        if len(token) < 2 or token.isdigit() or is_stopword(token):
            continue
        filtered.append(token)
    return filtered


def compute_df(doc_tokens: Dict[str, List[str]]) -> Dict[str, int]:
    df: Dict[str, int] = defaultdict(int)
    for tokens in doc_tokens.values():
        for term in set(tokens):
            df[term] += 1
    return dict(df)


def _compute_term_vector(
    doc_tokens: Dict[str, List[str]],
    docnos: List[str],
    df: Dict[str, int],
    num_total_docs: int,
) -> Dict[str, float]:
    if not docnos or num_total_docs <= 0:
        return {}

    term_counts: Dict[str, float] = defaultdict(float)
    contributing_docs = 0

    for docno in docnos:
        if docno not in doc_tokens:
            continue
        contributing_docs += 1
        tokens = filter_tokens(doc_tokens[docno])
        for term, count in Counter(tokens).items():
            term_counts[term] += count

    if contributing_docs == 0:
        return {}

    vector: Dict[str, float] = {}
    for term, total_count in term_counts.items():
        term_df = df.get(term, 0)
        if term_df <= 0:
            continue
        idf = math.log((num_total_docs + 1) / term_df)
        if idf <= 0:
            continue
        avg_tf = total_count / contributing_docs
        vector[term] = avg_tf * idf
    return vector


def rocchio_reformulate(
    doc_tokens: Dict[str, List[str]],
    query_text: str,
    relevant_docs: List[str],
    df: Dict[str, int],
    num_total_docs: int,
    nonrelevant_docs: Optional[List[str]] = None,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.0,
    expansion_terms: int = 20,
    original_boost: float = 3.0,
) -> List[Tuple[str, float]]:
    query_terms = filter_tokens(tokenize(query_text))
    original_terms: Set[str] = set(query_terms)

    relevant_vector = (
        _compute_term_vector(doc_tokens, relevant_docs, df, num_total_docs)
        if relevant_docs
        else {}
    )
    nonrelevant_vector = (
        _compute_term_vector(doc_tokens, nonrelevant_docs, df, num_total_docs)
        if nonrelevant_docs
        else {}
    )

    expansion_scores: Dict[str, float] = {}
    for term, weight in relevant_vector.items():
        expansion_scores[term] = expansion_scores.get(term, 0.0) + beta * weight
    for term, weight in nonrelevant_vector.items():
        expansion_scores[term] = expansion_scores.get(term, 0.0) - gamma * weight

    expansion_candidates = [
        (term, score)
        for term, score in expansion_scores.items()
        if score > 0 and term not in original_terms
    ]
    expansion_candidates.sort(key=lambda pair: pair[1], reverse=True)
    top_expansion = expansion_candidates[:expansion_terms]

    if top_expansion:
        max_weight = max(weight for _, weight in top_expansion)
        if max_weight > 0:
            top_expansion = [
                (term, weight / max_weight) for term, weight in top_expansion
            ]

    weighted_terms: List[Tuple[str, float]] = [
        (term, alpha * original_boost) for term in original_terms
    ]
    weighted_terms.extend(top_expansion)
    return weighted_terms


def pseudo_relevance_feedback(
    doc_tokens: Dict[str, List[str]],
    query_text: str,
    initial_results: List[Tuple[str, float]],
    df: Dict[str, int],
    num_total_docs: int,
    top_k_feedback: int = 10,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.0,
) -> List[Tuple[str, float]]:
    relevant_docs = [docno for docno, _ in initial_results[:top_k_feedback]]
    nonrelevant_docs: Optional[List[str]] = None
    if gamma > 0:
        nonrelevant_docs = [
            docno
            for docno, _ in initial_results[
                top_k_feedback : min(2 * top_k_feedback, len(initial_results))
            ]
        ]

    return rocchio_reformulate(
        doc_tokens,
        query_text,
        relevant_docs,
        df,
        num_total_docs,
        nonrelevant_docs=nonrelevant_docs,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
