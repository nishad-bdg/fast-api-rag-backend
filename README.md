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

Tests (no API keys or network needed): `uv run pytest`

The API has no authentication. Do not expose it publicly as is.
The Pinecone index is created on the first request if it does not exist.
