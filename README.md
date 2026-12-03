# rag-backend

FastAPI + LangChain + Pinecone + OpenAI.

```bash
uv sync
cp .env.example .env   # fill in both API keys
uv run fastapi dev
```

API docs: http://localhost:8000/docs

| Method | Path      | Body                                  |
|--------|-----------|---------------------------------------|
| GET    | `/health` |                                       |
| POST   | `/ingest` | multipart `file` (.pdf, .txt, .md)    |
| POST   | `/query`  | `{"question": "...", "k": 4}`         |
| GET    | `/evaluation` | saved evaluation results          |

Tests (no API keys or network needed): `uv run pytest`

The API has no authentication. Do not expose it publicly as is.
The Pinecone index is created on the first request if it does not exist.

## Layout

```
app/
  main.py        app setup and CORS
  core/          settings
  api/           router, dependency wiring, one route module per resource
  schemas/       request and response models
  services/      business logic: loading, ingestion, query
  clients/       OpenAI and Pinecone construction
tests/           one test file per route module, shared fixtures in conftest.py
```

## Evaluation

```bash
uv run --group eval python -m evaluation.run_eval
```

Sweeps chunk size, overlap, k and embedding model on `../sample-data`, scores retrieval and
answers, and writes CSVs and graphs to `evaluation/results/`. Makes real, paid OpenAI calls.
