from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def dataset_dir() -> Path:
    return repo_root() / "dataset"


def artifacts_dir() -> Path:
    return repo_root() / "artifacts"


def coll_dir() -> Path:
    return dataset_dir() / "coll"


def index_dir() -> Path:
    return artifacts_dir() / "index"


def topics_path() -> Path:
    return dataset_dir() / "topics1-50.txt"


def qrels_path() -> Path:
    return dataset_dir() / "qrels1-50ap.txt"


def bm25_run_path() -> Path:
    return artifacts_dir() / "runs" / "bm25_title.run"


def rocchio_run_path() -> Path:
    return artifacts_dir() / "runs" / "rocchio_prf.run"


def sanitize_model_id(model_id: str) -> str:
    return model_id.replace(":", "_").replace("/", "_")


def llm_run_path_for_model(model_id: str) -> Path:
    return artifacts_dir() / "runs" / f"rocchio_llm_{sanitize_model_id(model_id)}.run"


def llm_qwen_run_path() -> Path:
    return llm_run_path_for_model("qwen3.5:9b")


def llm_llama_run_path() -> Path:
    return llm_run_path_for_model("llama3:8b-instruct-q8_0")


def llm_deepseek_run_path() -> Path:
    return llm_run_path_for_model("deepseek-ai/DeepSeek-V4-Flash")
