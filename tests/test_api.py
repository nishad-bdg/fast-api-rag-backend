import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ.setdefault("OPENAI_API_KEY", "test")
os.environ.setdefault("PINECONE_API_KEY", "test")

from app.deps import get_ingest_service, get_query_service  # noqa: E402
from app.main import app  # noqa: E402
from app.services.ingestion import IngestionService  # noqa: E402
from app.services.query import QueryService  # noqa: E402


@pytest.fixture
def client():
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    llm = FakeListChatModel(responses=["Paris"])
    app.dependency_overrides[get_ingest_service] = lambda: IngestionService(store, splitter)
    app.dependency_overrides[get_query_service] = lambda: QueryService(store, llm)
    yield TestClient(app)
    app.dependency_overrides.clear()


def upload(client, name, content):
    return client.post("/ingest", files={"file": (name, content)})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize(
    "name,content", [("a.exe", b"x"), ("empty.txt", b""), ("broken.pdf", b"not a pdf")]
)
def test_unusable_upload_is_rejected(client, name, content):
    assert upload(client, name, content).status_code == 400


def test_oversized_upload_is_rejected(client):
    assert upload(client, "big.txt", b"x" * (10 * 1024 * 1024 + 1)).status_code == 413


def test_ingest_then_query(client):
    ingested = upload(client, "facts.txt", b"Paris is the capital of France.")
    assert ingested.json() == {"filename": "facts.txt", "chunks": 1}

    body = client.post("/query", json={"question": "Capital of France?"}).json()
    assert body["answer"] == "Paris"
    assert body["sources"][0]["source"] == "facts.txt"


def test_empty_question_is_rejected(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
