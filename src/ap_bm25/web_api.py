from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ap_bm25.cli_paths import coll_dir as default_coll_dir, index_dir, topics_path
from ap_bm25.query_service import OllamaUnavailableError, QueryService


def _filter_llm_models(models: list[str]) -> list[str]:
    return [model.strip() for model in models if model and model.strip()]


def create_app(service: QueryService) -> FastAPI:
    app = FastAPI()
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.exception_handler(OllamaUnavailableError)
    async def ollama_unavailable_handler(
        _request: Request,
        exc: OllamaUnavailableError,
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": f"Internal server error: {exc}"},
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        if exc.status_code == 404:
            return JSONResponse(status_code=404, content={"error": "Not found"})
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})

    @app.get("/api/metadata")
    def get_metadata() -> dict:
        return service.metadata()

    @app.get("/api/topics")
    def get_topics() -> dict:
        return {"topics": service.topic_list()}

    @app.get("/api/relevant-docnos")
    def get_relevant_docnos(topic_id: str = "") -> dict:
        return service.relevant_docnos(topic_id)

    @app.get("/api/search")
    def search(
        query: str = "",
        topic_id: str | None = None,
        top_k: int = Query(default=10, ge=1, le=100),
        feedback_k: int = Query(default=5, ge=1, le=20),
        llm_model: list[str] = Query(default=[]),
    ) -> dict:
        return service.search(
            query=query,
            top_k=top_k,
            feedback_k=feedback_k,
            topic_id=topic_id or None,
            llm_models=_filter_llm_models(llm_model),
        )

    return app


@lru_cache(maxsize=1)
def _build_service(index_dir: Path, topics_path: Path) -> QueryService:
    return QueryService(
        index_dir=index_dir,
        topics_path=topics_path,
        coll_dir=default_coll_dir(),
    )


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Serve AP88 BM25 and Rocchio query results")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--index-dir", type=Path, default=index_dir())
    parser.add_argument("--topics-path", type=Path, default=topics_path())
    args = parser.parse_args()

    service = _build_service(args.index_dir, args.topics_path)
    app = create_app(service)
    print(f"Serving AP88 query API at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
