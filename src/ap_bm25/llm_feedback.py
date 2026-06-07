from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from openai import BadRequestError, OpenAI

from ap_bm25.lucene_utils import weighted_terms_to_query_string
from ap_bm25.rocchio import (
    STOPWORDS_FOR_PROMPT,
    is_stopword,
    rocchio_reformulate,
)


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_COMPARE_MODEL = "llama3:8b-instruct-q8_0"
DEFAULT_DEEPINFRA_MODEL = "deepseek-ai/DeepSeek-V4-Flash"
KIMI_DEEPINFRA_MODEL = "moonshotai/Kimi-K2.6"
DEEPINFRA_WEB_MODELS: tuple[str, ...] = (
    DEFAULT_DEEPINFRA_MODEL,
    KIMI_DEEPINFRA_MODEL,
)
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
DEFAULT_EXCERPT_CHARS = 600
DEFAULT_MAX_EXPANSION_TERMS = 10

SYSTEM_PROMPT = (
    "You are an information retrieval assistant. Given a search query and a ranked list "
    "of candidate documents, you decide which documents are truly relevant and you "
    "suggest additional content-word keywords that would help retrieve more relevant "
    "documents. Never use stopwords (function words) in expansion_terms. "
    "Always respond with a single JSON object and nothing else."
)

USER_TEMPLATE = """Query: {query}

Candidate documents (docno followed by an excerpt):
{candidates}

Stopwords (do not use any of these in expansion_terms; they are removed automatically):
{stopwords}

Tasks:
1. Pick the docnos that are clearly relevant to the query. Be selective — only choose documents whose excerpt directly addresses the query topic.
2. Suggest up to {max_terms} single-word expansion terms (lowercase, no punctuation) that capture the main topic and would help retrieve other relevant documents. Use only content words not listed above as stopwords.

Respond with JSON containing relevant_docnos and expansion_terms arrays."""


LLM_FEEDBACK_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "relevant_docnos": {"type": "array", "items": {"type": "string"}},
        "expansion_terms": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["relevant_docnos", "expansion_terms"],
    "additionalProperties": False,
}


def _structured_output_disabled() -> bool:
    value = os.getenv("LLM_STRUCTURED_OUTPUT", "1").lower()
    return value in ("0", "false", "no", "off")


def _feedback_response_format() -> dict | None:
    if _structured_output_disabled():
        return None
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "llm_relevance_feedback",
            "strict": True,
            "schema": LLM_FEEDBACK_JSON_SCHEMA,
        },
    }


@dataclass
class LLMFeedbackConfig:
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    model: str = DEFAULT_OLLAMA_MODEL
    api_key: str = "ollama"
    temperature: float = 0.0
    max_tokens: int = 400
    excerpt_chars: int = DEFAULT_EXCERPT_CHARS
    max_expansion_terms: int = DEFAULT_MAX_EXPANSION_TERMS

    @property
    def is_ollama(self) -> bool:
        return self.api_key == "ollama"

    @classmethod
    def ollama_from_env(cls) -> "LLMFeedbackConfig":
        model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        return cls(
            base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
            model=model,
            api_key="ollama",
            max_tokens=_default_max_tokens_for_model(model),
        )

    @classmethod
    def deepinfra_from_env(cls) -> "LLMFeedbackConfig":
        api_key = os.getenv("DEEPINFRA_TOKEN")
        if not api_key:
            raise RuntimeError("DEEPINFRA_TOKEN is not set")
        model = os.getenv("DEEPINFRA_MODEL", DEFAULT_DEEPINFRA_MODEL)
        return cls(
            base_url=DEEPINFRA_BASE_URL,
            model=model,
            api_key=api_key,
            max_tokens=_default_max_tokens_for_model(model),
        )

    @classmethod
    def web_model_registry(cls) -> Dict[str, "LLMFeedbackConfig"]:
        primary = cls.ollama_from_env()
        compare_model = cls.compare_model_from_env()
        compare = primary.for_model(compare_model)
        registry: Dict[str, LLMFeedbackConfig] = {
            primary.model: primary,
            compare.model: compare,
        }
        token = os.getenv("DEEPINFRA_TOKEN")
        if token:
            for model_id in _deepinfra_web_model_ids():
                registry[model_id] = cls(
                    base_url=DEEPINFRA_BASE_URL,
                    model=model_id,
                    api_key=token,
                    max_tokens=_default_max_tokens_for_model(model_id),
                )
        return registry

    @classmethod
    def web_model_list(cls) -> List[str]:
        registry = cls.web_model_registry()
        primary = cls.ollama_from_env()
        compare_model = cls.compare_model_from_env()
        ordered = [primary.model, compare_model]
        for model_id in registry:
            if model_id not in ordered:
                ordered.append(model_id)
        return ordered

    @classmethod
    def web_model_providers(cls) -> Dict[str, str]:
        registry = cls.web_model_registry()
        return {
            model_id: "ollama" if config.is_ollama else "deepinfra"
            for model_id, config in registry.items()
        }

    @classmethod
    def from_env(cls) -> "LLMFeedbackConfig":
        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        if provider == "ollama":
            return cls(
                base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
                model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                api_key="ollama",
            )
        if provider == "deepinfra":
            return cls.deepinfra_from_env()
        raise RuntimeError(f"Unknown LLM_PROVIDER: {provider}")

    @classmethod
    def compare_model_from_env(cls) -> str:
        return os.getenv("OLLAMA_COMPARE_MODEL", DEFAULT_OLLAMA_COMPARE_MODEL)

    def for_model(self, model: str) -> "LLMFeedbackConfig":
        return LLMFeedbackConfig(
            base_url=self.base_url,
            model=model,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=_default_max_tokens_for_model(model, self.max_tokens),
            excerpt_chars=self.excerpt_chars,
            max_expansion_terms=self.max_expansion_terms,
        )


def _deepinfra_web_model_ids() -> List[str]:
    models = list(DEEPINFRA_WEB_MODELS)
    extra = os.getenv("DEEPINFRA_MODEL")
    if extra and extra not in models:
        models.append(extra)
    return models


def _default_max_tokens_for_model(model: str, fallback: int = 400) -> int:
    normalized = model.lower()
    if normalized.startswith("qwen3.5"):
        return 800
    if "kimi" in normalized or normalized.startswith("moonshotai/"):
        return 8192
    return fallback


def _ollama_disable_thinking_extra_body(config: LLMFeedbackConfig) -> dict[str, str] | None:
    """Qwen 3.5 on Ollama spends the token budget on thinking unless disabled."""
    if not config.is_ollama:
        return None
    if config.model.lower().startswith("qwen3.5"):
        return {"reasoning_effort": "none"}
    return None


def _extract_assistant_content(message: object) -> str:
    content = getattr(message, "content", None) or ""
    if str(content).strip():
        return str(content)

    for field in ("reasoning", "reasoning_content"):
        alternate = getattr(message, field, None)
        if not alternate:
            continue
        match = _JSON_PATTERN.search(str(alternate))
        if match:
            return match.group(0)
    return ""


def _build_client(config: LLMFeedbackConfig) -> OpenAI:
    return OpenAI(api_key=config.api_key, base_url=config.base_url)


def _doc_excerpt(tokens: List[str], char_budget: int) -> str:
    if not tokens:
        return ""
    text = " ".join(tokens)
    if len(text) <= char_budget:
        return text
    return text[:char_budget].rstrip() + "..."


def _format_candidates(
    initial_results: List[Tuple[str, float]],
    doc_tokens: Dict[str, List[str]],
    top_k_feedback: int,
    excerpt_chars: int,
) -> Tuple[str, List[str]]:
    lines: List[str] = []
    docnos: List[str] = []
    for docno, _ in initial_results[:top_k_feedback]:
        tokens = doc_tokens.get(docno, [])
        excerpt = _doc_excerpt(tokens, excerpt_chars)
        lines.append(f"[{docno}] {excerpt}")
        docnos.append(docno)
    return "\n\n".join(lines), docnos


_JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


def _fields_from_payload(payload: object) -> Tuple[List[str], List[str]]:
    if not isinstance(payload, dict):
        return [], []
    relevant = [str(x).strip() for x in payload.get("relevant_docnos", []) if str(x).strip()]
    terms = [str(x).strip().lower() for x in payload.get("expansion_terms", []) if str(x).strip()]
    cleaned_terms = [
        t for t in terms if t.isalnum() and not t.isdigit() and not is_stopword(t)
    ]
    return relevant, cleaned_terms


def _parse_llm_response(content: str, *, structured: bool = False) -> Tuple[List[str], List[str]]:
    text = content.strip()
    if structured and text:
        try:
            return _fields_from_payload(json.loads(text))
        except json.JSONDecodeError:
            pass

    match = _JSON_PATTERN.search(content)
    if not match:
        return [], []
    try:
        return _fields_from_payload(json.loads(match.group(0)))
    except json.JSONDecodeError:
        return [], []


def _create_feedback_completion(
    client: OpenAI,
    request_kwargs: dict,
) -> Tuple[object, bool]:
    """Call chat completions; prefer json_schema when supported."""
    response_format = _feedback_response_format()
    if response_format:
        try:
            response = client.chat.completions.create(
                **request_kwargs,
                response_format=response_format,
            )
            return response, True
        except BadRequestError:
            pass
    response = client.chat.completions.create(**request_kwargs)
    return response, False


def llm_relevance_feedback(
    doc_tokens: Dict[str, List[str]],
    query_text: str,
    initial_results: List[Tuple[str, float]],
    df: Dict[str, int],
    num_total_docs: int,
    top_k_feedback: int = 10,
    config: LLMFeedbackConfig | None = None,
    client: OpenAI | None = None,
) -> str:
    """Reformulate the query using LLM-judged relevance feedback."""
    config = config or LLMFeedbackConfig.from_env()
    client = client or _build_client(config)

    candidates_block, candidate_docnos = _format_candidates(
        initial_results,
        doc_tokens,
        top_k_feedback=top_k_feedback,
        excerpt_chars=config.excerpt_chars,
    )
    if not candidate_docnos:
        return query_text

    user_prompt = USER_TEMPLATE.format(
        query=query_text,
        candidates=candidates_block,
        max_terms=config.max_expansion_terms,
        stopwords=STOPWORDS_FOR_PROMPT,
    )

    request_kwargs: dict = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    extra_body = _ollama_disable_thinking_extra_body(config)
    if extra_body:
        request_kwargs["extra_body"] = extra_body

    response, used_structured = _create_feedback_completion(client, request_kwargs)
    content = _extract_assistant_content(response.choices[0].message)
    relevant_docnos, expansion_terms = _parse_llm_response(
        content, structured=used_structured
    )

    valid_relevant = [d for d in relevant_docnos if d in set(candidate_docnos)]
    fallback_relevant = [d for d, _ in initial_results[:top_k_feedback]]
    relevant_for_rocchio = valid_relevant or fallback_relevant

    weighted_terms = rocchio_reformulate(
        doc_tokens,
        query_text,
        relevant_for_rocchio,
        df,
        num_total_docs,
        nonrelevant_docs=None,
        alpha=1.0,
        beta=1.0,
        gamma=0.0,
    )

    if expansion_terms:
        existing = {term for term, _ in weighted_terms}
        for term in expansion_terms:
            if term not in existing and not is_stopword(term):
                weighted_terms.append((term, 1.0))
                existing.add(term)

    return weighted_terms_to_query_string(weighted_terms)
