# AP88 IR Demo (BM25 + Rocchio + LLM)

BM25 baseline on AP88 with Rocchio pseudo-relevance feedback, LLM-judged Rocchio, and a Vite + React web demo — all built on pyLucene.

## Scope

- Index AP88 `<TEXT>` and `<HEAD>` fields.
- Run title-only queries from `dataset/topics1-50.txt`.
- Write TREC run file (`topic Q0 docno rank score run_tag`).
- Evaluate against `dataset/qrels1-50ap.txt` with MAP, NDCG@k, P@k, Recall@k.

**Capabilities:** indexing (`index_corpus`), retrieval — BM25, Rocchio PRF, LLM-judged Rocchio (`search_topics`, `rocchio_search`), evaluation + web API (`evaluate_run`, `web_api`).

## Commands

[Dockerfile](Dockerfile) uses `coady/pylucene`. Run from the repository root:

```bash
docker compose run --rm index
docker compose run --rm search
docker compose run --rm rocchio          # optional PRF
docker compose run --rm rocchio-llm      # optional LLM (Ollama on host)
docker compose run --rm eval-bm25
docker compose run --rm eval-rocchio
docker compose run --rm eval-llm-qwen
docker compose run --rm eval-llm-llama
docker compose run --rm eval-llm-deepseek
```

BM25 defaults (`k1=1.2`, `b=0.75`, `top_k=1000`) live in [`src/ap_bm25/defaults.py`](src/ap_bm25/defaults.py).

`rocchio-llm` and `web-api` reach host Ollama via `host.docker.internal` (configured in [docker-compose.yml](docker-compose.yml)).

### Web UI

```bash
docker compose run --rm web-api          # API on http://127.0.0.1:28000
cd web && npm install && npm run dev
```

The Vite dev server proxies `/api` to the `web-api` service.

## LLM configuration

Pull Ollama models on the host before first use:

```bash
ollama pull qwen3.5:9b
ollama pull llama3:8b-instruct-q8_0
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_MODEL` | `qwen3.5:9b` | Primary model |
| `OLLAMA_COMPARE_MODEL` | `llama3:8b-instruct-q8_0` | Comparison model for batch runs |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible Ollama URL |

The web UI **LLM model** dropdown lists Ollama models; batch LLM Rocchio writes separate TREC run files per model.

### Cloud LLM (DeepInfra, optional)

When `DEEPINFRA_TOKEN` is set, the dropdown also lists [DeepSeek-V4-Flash](https://deepinfra.com/deepseek-ai/DeepSeek-V4-Flash) and [Kimi K2.6](https://deepinfra.com/moonshotai/Kimi-K2.6). Do not set `LLM_PROVIDER=deepinfra` for the web UI.

Add to a repo-root `.env` file (gitignored):

```bash
DEEPINFRA_TOKEN=your_token_here
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `DEEPINFRA_TOKEN` | — | API token (required for cloud models) |
| `DEEPINFRA_MODEL` | `deepseek-ai/DeepSeek-V4-Flash` | Default for `LLM_PROVIDER=deepinfra`; also added to web UI list |
