import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

# must be set before the app is imported
os.environ.setdefault("OPENAI_API_KEY", "test")
os.environ.setdefault("PINECONE_API_KEY", "test")

from app.api.deps import get_ingest_service, get_query_service  # noqa: E402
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


@pytest.fixture
def upload(client):
    return lambda name, content: client.post("/ingest", files={"file": (name, content)})
