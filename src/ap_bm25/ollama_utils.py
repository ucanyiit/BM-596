from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from ap_bm25.llm_feedback import LLMFeedbackConfig


def ollama_native_base_url(openai_base_url: str) -> str:
    """Convert OpenAI-compatible base URL (…/v1) to Ollama root URL."""
    parsed = urlparse(openai_base_url.rstrip("/"))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return f"{parsed.scheme}://{parsed.netloc}{path or ''}".rstrip("/")


def is_local_ollama_host(openai_base_url: str) -> bool:
    host = urlparse(openai_base_url).hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}


def is_ollama_up(openai_base_url: str, timeout: float = 2.0) -> bool:
    native = ollama_native_base_url(openai_base_url)
    request = urllib.request.Request(f"{native}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _list_model_names(openai_base_url: str) -> list[str]:
    native = ollama_native_base_url(openai_base_url)
    request = urllib.request.Request(f"{native}/api/tags", method="GET")
    with urllib.request.urlopen(request, timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    models = payload.get("models", [])
    names: list[str] = []
    for entry in models:
        if isinstance(entry, dict):
            name = entry.get("name", "")
            if name:
                names.append(str(name))
    return names


def _model_available(model: str, available: list[str]) -> bool:
    if model in available:
        return True
    # Ollama tags may omit ":latest" suffix.
    if ":" not in model:
        return any(name == model or name.startswith(f"{model}:") for name in available)
    base = model.split(":", 1)[0]
    return any(name == model or name.startswith(f"{base}:") for name in available)


def _start_ollama_serve() -> None:
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _pull_model(model: str, timeout: float = 600.0) -> None:
    subprocess.run(
        ["ollama", "pull", model],
        check=True,
        timeout=timeout,
        capture_output=True,
    )


def ensure_ollama_ready(
    config: LLMFeedbackConfig,
    *,
    startup_timeout: float = 30.0,
    pull_timeout: float = 600.0,
) -> None:
    """Ensure Ollama is reachable and the configured model is available."""
    base_url = config.base_url

    if not is_ollama_up(base_url):
        if not is_local_ollama_host(base_url):
            raise RuntimeError(
                "Ollama is not reachable. Start Ollama on the host "
                f"(expected at {ollama_native_base_url(base_url)}) and retry."
            )
        _start_ollama_serve()
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if is_ollama_up(base_url):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(
                f"Ollama did not become ready within {startup_timeout:.0f}s. "
                "Install Ollama and run `ollama serve`, then retry."
            )

    available = _list_model_names(base_url)
    if not _model_available(config.model, available):
        if not is_local_ollama_host(base_url):
            raise RuntimeError(
                f"Model {config.model!r} is not available on Ollama at "
                f"{ollama_native_base_url(base_url)}. Pull it on the host with "
                f"`ollama pull {config.model}`."
            )
        try:
            _pull_model(config.model, timeout=pull_timeout)
        except subprocess.CalledProcessError as error:
            stderr = error.stderr.decode("utf-8", errors="replace").strip()
            detail = f": {stderr}" if stderr else ""
            raise RuntimeError(f"Failed to pull model {config.model!r}{detail}") from error
        except FileNotFoundError as error:
            raise RuntimeError(
                "The `ollama` CLI was not found. Install Ollama from https://ollama.com "
                "and ensure it is on PATH."
            ) from error

        if not _model_available(config.model, _list_model_names(base_url)):
            raise RuntimeError(f"Model {config.model!r} is still not available after pull.")


def ensure_ollama_models_ready(
    configs: Sequence["LLMFeedbackConfig"],
    *,
    startup_timeout: float = 30.0,
    pull_timeout: float = 3600.0,
) -> None:
    """Ensure Ollama is reachable and every configured model is available."""
    seen: set[str] = set()
    for config in configs:
        if config.model in seen:
            continue
        seen.add(config.model)
        ensure_ollama_ready(
            config,
            startup_timeout=startup_timeout,
            pull_timeout=pull_timeout,
        )
