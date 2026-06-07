from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ap_bm25.ap_parser import APDocument, Topic, parse_ap_collection, parse_qrels, parse_topics
from ap_bm25.cli_paths import qrels_path as default_qrels_path
from ap_bm25.defaults import DEFAULT_B, DEFAULT_K1
from ap_bm25.llm_feedback import LLMFeedbackConfig
from ap_bm25.lucene_utils import (
    CONTENTS_FIELD,
    index_include_head,
    make_query_parser,
    normalize_docno,
    normalize_query_text,
    open_lucene_searcher,
    run_lucene_query,
)
from ap_bm25.ollama_utils import ensure_ollama_ready
from ap_bm25.query_utils import load_doc_tokens_from_documents
from ap_bm25.reformulation import reformulate_and_search
from ap_bm25.rocchio import compute_df


class OllamaUnavailableError(RuntimeError):
    pass


def _topic_payload(topic: Topic) -> Dict[str, str]:
    return {
        "topic_id": topic.topic_id,
        "title": topic.title,
        "desc": topic.desc,
        "narr": topic.narr,
    }


def _document_title(document: APDocument) -> str:
    if document.head.strip():
        return document.head.strip()
    first_line = document.text.strip().splitlines()
    return first_line[0][:120] if first_line else document.docno


def _document_payload(document: APDocument | None) -> Dict[str, str]:
    if document is None:
        return {"title": "", "summary": ""}

    title = _document_title(document)
    summary_source = " ".join(document.combined_text.split())
    if len(summary_source) <= 240:
        summary = summary_source
    else:
        summary = f"{summary_source[:237].rstrip()}..."

    return {
        "title": title,
        "summary": summary,
    }


def _document_body_fields(document: APDocument | None) -> Dict[str, str]:
    if document is None:
        return {"head": "", "text": ""}
    return {"head": document.head, "text": document.text}


def _get_document(documents: Dict[str, APDocument], docno: str) -> APDocument | None:
    normalized = normalize_docno(docno)
    return documents.get(normalized) or documents.get(docno)


def _result_payload(results: List[tuple[str, float]], documents: Dict[str, APDocument]) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for rank, (docno, score) in enumerate(results, start=1):
        document = _get_document(documents, docno)
        payload.append(
            {
                "docno": normalize_docno(docno),
                "rank": rank,
                "score": round(score, 6),
                **_document_payload(document),
                **_document_body_fields(document),
            }
        )
    return payload


class QueryService:
    def __init__(self, index_dir: Path, topics_path: Path, coll_dir: Path) -> None:
        self.index_dir = index_dir
        self.topics_path = topics_path
        self.qrels_path = default_qrels_path()
        self.coll_dir = coll_dir
        self.topics = parse_topics(topics_path)
        self.qrels = parse_qrels(self.qrels_path)
        self.documents = self._load_documents(coll_dir)
        self.include_head = index_include_head(index_dir)
        self.doc_tokens = load_doc_tokens_from_documents(
            self.documents, include_head=self.include_head
        )
        self.document_count = len(self.doc_tokens)
        self.df = compute_df(self.doc_tokens)
        self.average_document_length = (
            sum(len(tokens) for tokens in self.doc_tokens.values()) / self.document_count
            if self.document_count
            else 0.0
        )
        self.llm_model_configs = LLMFeedbackConfig.web_model_registry()
        self.llm_models = LLMFeedbackConfig.web_model_list()
        self.llm_primary = LLMFeedbackConfig.ollama_from_env()
        self.llm_config = self.llm_model_configs.get(
            self.llm_primary.model,
            self.llm_primary,
        )
        self.llm_model_providers = LLMFeedbackConfig.web_model_providers()

    @staticmethod
    def _load_documents(coll_dir: Path) -> Dict[str, APDocument]:
        documents: Dict[str, APDocument] = {}
        if not coll_dir.exists():
            return documents

        docs_iter, _ = parse_ap_collection(coll_dir)
        for document in docs_iter:
            documents[normalize_docno(document.docno)] = document
        return documents

    def _lucene_search(
        self,
        query_text: str,
        top_k: int,
        *,
        escape: bool = True,
    ) -> List[Tuple[str, float]]:
        with open_lucene_searcher(self.index_dir, DEFAULT_K1, DEFAULT_B) as searcher:
            parser = make_query_parser(CONTENTS_FIELD)
            return run_lucene_query(searcher, parser, query_text, top_k, escape=escape)

    def metadata(self) -> Dict[str, Any]:
        return {
            "document_count": self.document_count,
            "average_document_length": round(self.average_document_length, 4),
            "topics_count": len(self.topics),
            "llm_provider": "ollama",
            "llm_model": self.llm_config.model,
            "llm_models": self.llm_models,
            "llm_model_providers": self.llm_model_providers,
            "ollama_base_url": self.llm_config.base_url,
        }

    def _resolve_llm_config(self, llm_model: str | None) -> LLMFeedbackConfig:
        if llm_model and llm_model in self.llm_model_configs:
            return self.llm_model_configs[llm_model]
        return self.llm_config

    def topic_list(self) -> List[Dict[str, str]]:
        return [_topic_payload(topic) for _, topic in sorted(self.topics.items(), key=lambda item: int(item[0]))]

    def _relevant_docnos(self, topic_id: str) -> List[str]:
        topic_qrels = self.qrels.get(topic_id, {})
        return sorted(
            normalize_docno(docno)
            for docno, rel in topic_qrels.items()
            if rel > 0
        )

    def relevant_docnos(self, topic_id: str) -> Dict[str, Any]:
        if not topic_id:
            raise ValueError("topic_id is required")
        if topic_id not in self.qrels:
            raise ValueError(f"Unknown topic: {topic_id}")
        return {
            "topic_id": topic_id,
            "relevant_docnos": self._relevant_docnos(topic_id),
        }

    def _resolve_query(self, query: str, topic_id: str | None = None) -> str:
        query = normalize_query_text(query)
        if not query and topic_id and topic_id in self.topics:
            query = normalize_query_text(self.topics[topic_id].title)
        return query

    def search_bm25(
        self,
        query: str,
        top_k: int,
        topic_id: str | None = None,
    ) -> Dict[str, Any]:
        query = self._resolve_query(query, topic_id)
        if not query:
            return {
                "query": "",
                "topic_id": topic_id,
                "duration_ms": 0.0,
                "results": [],
            }

        started_at = time.perf_counter()
        bm25_results = self._lucene_search(query, top_k)
        duration_ms = (time.perf_counter() - started_at) * 1000
        return {
            "query": query,
            "topic_id": topic_id,
            "duration_ms": round(duration_ms, 2),
            "results": _result_payload(bm25_results, self.documents),
        }

    def search_rocchio(
        self,
        query: str,
        top_k: int,
        feedback_k: int,
        topic_id: str | None = None,
    ) -> Dict[str, Any]:
        query = self._resolve_query(query, topic_id)
        if not query:
            return {
                "query": "",
                "topic_id": topic_id,
                "reformulated_query": "",
                "duration_ms": 0.0,
                "results": [],
            }

        started_at = time.perf_counter()
        reformulated_query, rocchio_results = reformulate_and_search(
            self._lucene_search,
            self.doc_tokens,
            self.df,
            self.document_count,
            query,
            top_k,
            feedback_k,
            "prf",
        )
        duration_ms = (time.perf_counter() - started_at) * 1000
        return {
            "query": query,
            "topic_id": topic_id,
            "reformulated_query": reformulated_query,
            "duration_ms": round(duration_ms, 2),
            "results": _result_payload(rocchio_results, self.documents),
        }

    def search_rocchio_llm(
        self,
        query: str,
        top_k: int,
        feedback_k: int,
        topic_id: str | None = None,
        llm_config: LLMFeedbackConfig | None = None,
    ) -> Dict[str, Any]:
        llm_config = llm_config or self.llm_config
        query = self._resolve_query(query, topic_id)
        if not query:
            return {
                "query": "",
                "topic_id": topic_id,
                "model": llm_config.model,
                "reformulated_query": "",
                "duration_ms": 0.0,
                "results": [],
            }

        started_at = time.perf_counter()
        try:
            if llm_config.is_ollama:
                ensure_ollama_ready(llm_config)
            reformulated_query, llm_results = reformulate_and_search(
                self._lucene_search,
                self.doc_tokens,
                self.df,
                self.document_count,
                query,
                top_k,
                feedback_k,
                "llm",
                llm_config,
            )
        except OllamaUnavailableError:
            raise
        except Exception as error:
            raise OllamaUnavailableError(f"LLM search failed: {error}") from error

        duration_ms = (time.perf_counter() - started_at) * 1000
        return {
            "query": query,
            "topic_id": topic_id,
            "model": llm_config.model,
            "reformulated_query": reformulated_query,
            "duration_ms": round(duration_ms, 2),
            "results": _result_payload(llm_results, self.documents),
        }

    def search(
        self,
        query: str,
        top_k: int,
        feedback_k: int,
        topic_id: str | None = None,
        llm_models: list[str | None] | None = None,
    ) -> Dict[str, Any]:
        # Never use `llm_models or [default]` — an empty list is falsy and would run a default LLM.
        models = [model for model in (llm_models or []) if model]
        common_kwargs = {"query": query, "top_k": top_k, "topic_id": topic_id}
        feedback_kwargs = {**common_kwargs, "feedback_k": feedback_k}

        with ThreadPoolExecutor() as executor:
            bm25_future = executor.submit(self.search_bm25, **common_kwargs)
            rocchio_future = executor.submit(self.search_rocchio, **feedback_kwargs)
            llm_futures = [
                (
                    llm_model,
                    executor.submit(
                        self.search_rocchio_llm,
                        **feedback_kwargs,
                        llm_config=self._resolve_llm_config(llm_model),
                    ),
                )
                for llm_model in models
            ]

            bm25_payload = bm25_future.result()
            rocchio_payload = rocchio_future.result()
            llm_runs = []
            for _llm_model, llm_future in llm_futures:
                llm_payload = llm_future.result()
                llm_runs.append(
                    {
                        "model": llm_payload["model"],
                        "reformulated_query": llm_payload["reformulated_query"],
                        "duration_ms": llm_payload["duration_ms"],
                        "results": llm_payload["results"],
                    }
                )

        payload: Dict[str, Any] = {
            "query": bm25_payload["query"],
            "topic_id": topic_id,
            "bm25": {
                "duration_ms": bm25_payload["duration_ms"],
                "results": bm25_payload["results"],
            },
            "rocchio": {
                "reformulated_query": rocchio_payload["reformulated_query"],
                "duration_ms": rocchio_payload["duration_ms"],
                "results": rocchio_payload["results"],
            },
            "llm_runs": llm_runs,
        }
        if topic_id and topic_id in self.qrels:
            payload["relevant_docnos"] = self._relevant_docnos(topic_id)
        return payload
