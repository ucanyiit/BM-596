import os

import pytest

from ap_bm25.llm_feedback import (
    DEFAULT_DEEPINFRA_MODEL,
    KIMI_DEEPINFRA_MODEL,
    LLMFeedbackConfig,
)


@pytest.fixture(autouse=True)
def _clear_deepinfra_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPINFRA_TOKEN", raising=False)
    monkeypatch.delenv("DEEPINFRA_MODEL", raising=False)


def test_web_model_registry_without_deepinfra_token() -> None:
    registry = LLMFeedbackConfig.web_model_registry()
    assert DEFAULT_DEEPINFRA_MODEL not in registry
    assert KIMI_DEEPINFRA_MODEL not in registry


def test_web_model_registry_with_deepinfra_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPINFRA_TOKEN", "test-token")

    registry = LLMFeedbackConfig.web_model_registry()
    providers = LLMFeedbackConfig.web_model_providers()

    assert DEFAULT_DEEPINFRA_MODEL in registry
    assert KIMI_DEEPINFRA_MODEL in registry
    assert registry[DEFAULT_DEEPINFRA_MODEL].api_key == "test-token"
    assert registry[KIMI_DEEPINFRA_MODEL].base_url == registry[DEFAULT_DEEPINFRA_MODEL].base_url
    assert providers[DEFAULT_DEEPINFRA_MODEL] == "deepinfra"
    assert providers[KIMI_DEEPINFRA_MODEL] == "deepinfra"


def test_web_model_registry_includes_custom_deepinfra_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = "custom/vendor-model"
    monkeypatch.setenv("DEEPINFRA_TOKEN", "test-token")
    monkeypatch.setenv("DEEPINFRA_MODEL", custom)

    registry = LLMFeedbackConfig.web_model_registry()

    assert custom in registry
    assert registry[custom].model == custom


def test_kimi_deepinfra_model_gets_high_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPINFRA_TOKEN", "test-token")

    registry = LLMFeedbackConfig.web_model_registry()

    assert registry[KIMI_DEEPINFRA_MODEL].max_tokens >= 8192
