import json
import os
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch

import pytest

from ap_bm25.llm_feedback import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_COMPARE_MODEL,
    DEFAULT_OLLAMA_MODEL,
    LLM_FEEDBACK_JSON_SCHEMA,
    LLMFeedbackConfig,
    STOPWORDS_FOR_PROMPT,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
    _build_client,
    _create_feedback_completion,
    _extract_assistant_content,
    _feedback_response_format,
    _fields_from_payload,
    _format_candidates,
    _ollama_disable_thinking_extra_body,
    _parse_llm_response,
    llm_relevance_feedback,
)


def test_feedback_json_schema_shape() -> None:
    assert set(LLM_FEEDBACK_JSON_SCHEMA["properties"]) == {
        "relevant_docnos",
        "expansion_terms",
    }
    assert LLM_FEEDBACK_JSON_SCHEMA["additionalProperties"] is False


def test_feedback_response_format_default_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_STRUCTURED_OUTPUT", raising=False)
    rf = _feedback_response_format()
    assert rf is not None
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] == LLM_FEEDBACK_JSON_SCHEMA


def test_feedback_response_format_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_STRUCTURED_OUTPUT", "0")
    assert _feedback_response_format() is None


def test_fields_from_payload_filters_stopwords() -> None:
    relevant, terms = _fields_from_payload(
        {
            "relevant_docnos": [" AP880101 ", ""],
            "expansion_terms": ["Valid", "the", "123", "topic"],
        }
    )
    assert relevant == ["AP880101"]
    assert terms == ["valid", "topic"]


def test_parse_llm_response_structured_direct_json() -> None:
    content = json.dumps(
        {"relevant_docnos": ["D1"], "expansion_terms": ["economy"]}
    )
    relevant, terms = _parse_llm_response(content, structured=True)
    assert relevant == ["D1"]
    assert terms == ["economy"]


def test_parse_llm_response_structured_invalid_falls_back_to_regex() -> None:
    content = 'Here is the result: {"relevant_docnos": ["D2"], "expansion_terms": []}'
    relevant, terms = _parse_llm_response(content, structured=True)
    assert relevant == ["D2"]
    assert terms == []


def test_parse_llm_response_unstructured_regex() -> None:
    content = 'noise {"relevant_docnos": ["X"], "expansion_terms": ["term"]} trailing'
    relevant, terms = _parse_llm_response(content, structured=False)
    assert relevant == ["X"]
    assert terms == ["term"]


def test_create_feedback_completion_uses_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_STRUCTURED_OUTPUT", raising=False)
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content='{"relevant_docnos":[],"expansion_terms":[]}'))]
    )

    _create_feedback_completion(client, {"model": "test", "messages": []})

    assert client.chat.completions.create.call_count == 1
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"]["type"] == "json_schema"


def test_create_feedback_completion_fallback_on_bad_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openai import BadRequestError

    monkeypatch.delenv("LLM_STRUCTURED_OUTPUT", raising=False)
    client = MagicMock()
    structured_error = BadRequestError(
        "unsupported response_format",
        response=MagicMock(status_code=400),
        body=None,
    )
    client.chat.completions.create.side_effect = [
        structured_error,
        MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(
                        content='{"relevant_docnos":[],"expansion_terms":[]}'
                    )
                )
            ]
        ),
    ]

    _create_feedback_completion(client, {"model": "test", "messages": []})

    assert client.chat.completions.create.call_count == 2
    assert "response_format" in client.chat.completions.create.call_args_list[0].kwargs
    assert "response_format" not in client.chat.completions.create.call_args_list[1].kwargs


def test_llm_relevance_feedback_passes_structured_flag_to_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_STRUCTURED_OUTPUT", raising=False)
    doc_tokens = {"D1": ["economy", "growth"]}
    initial = [("D1", 1.0)]

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "relevant_docnos": ["D1"],
                        "expansion_terms": ["inflation"],
                    }
                )
            )
        )
    ]

    client = MagicMock()
    client.chat.completions.create.return_value = mock_response

    with patch(
        "ap_bm25.llm_feedback._create_feedback_completion",
        return_value=(mock_response, True),
    ):
        result = llm_relevance_feedback(
            doc_tokens,
            "economy",
            initial,
            {"economy": 1, "growth": 1, "inflation": 1},
            1,
            top_k_feedback=1,
            config=LLMFeedbackConfig(model="test", api_key="key", base_url="http://x"),
            client=client,
        )

    assert "inflation" in result


def _ollama_integration_enabled() -> bool:
    return os.getenv("OLLAMA_INTEGRATION", "").lower() in ("1", "true", "yes")


def _ollama_reachable() -> bool:
    base = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    tags_url = base.replace("/v1", "") + "/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _probe_ollama_structured_output(model: str, max_tokens: int) -> None:
    """Minimal live check: structured json_schema parses on Ollama."""
    config = LLMFeedbackConfig(
        base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        model=model,
        api_key="ollama",
        max_tokens=max_tokens,
    )
    client = _build_client(config)
    candidates_block, _ = _format_candidates(
        [("AP880101-0001", 1.0), ("AP880101-0002", 0.5)],
        {
            "AP880101-0001": ["economy", "growth", "forecast"],
            "AP880101-0002": ["sports", "team", "won"],
        },
        top_k_feedback=2,
        excerpt_chars=200,
    )
    user_prompt = USER_TEMPLATE.format(
        query="economy growth",
        candidates=candidates_block,
        max_terms=5,
        stopwords=STOPWORDS_FOR_PROMPT,
    )
    request_kwargs: dict = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": config.max_tokens,
    }
    extra_body = _ollama_disable_thinking_extra_body(config)
    if extra_body:
        request_kwargs["extra_body"] = extra_body

    response, used_structured = _create_feedback_completion(client, request_kwargs)
    assert used_structured, f"{model}: expected json_schema; got unstructured fallback"

    content = _extract_assistant_content(response.choices[0].message)
    relevant, terms = _parse_llm_response(content, structured=True)
    assert content.strip(), f"{model}: empty content (finish={response.choices[0].finish_reason})"
    assert relevant or terms, f"{model}: parse produced no fields: {content!r}"


@pytest.mark.skipif(
    not _ollama_integration_enabled() or not _ollama_reachable(),
    reason="Set OLLAMA_INTEGRATION=1 and start Ollama (ollama serve)",
)
def test_ollama_llama_structured_output_integration() -> None:
    model = os.getenv("OLLAMA_COMPARE_MODEL", DEFAULT_OLLAMA_COMPARE_MODEL)
    _probe_ollama_structured_output(model, max_tokens=400)


@pytest.mark.skipif(
    not _ollama_integration_enabled() or not _ollama_reachable(),
    reason="Set OLLAMA_INTEGRATION=1 and start Ollama (ollama serve)",
)
def test_ollama_qwen_structured_output_integration() -> None:
    model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    max_tokens = 800 if model.lower().startswith("qwen3.5") else 400
    _probe_ollama_structured_output(model, max_tokens=max_tokens)
