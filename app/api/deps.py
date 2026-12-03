"""Wires concrete clients into services, for use with FastAPI Depends."""

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.clients.llm import get_llm
from app.clients.vector_store import get_vector_store
from app.core.config import get_settings
from app.services.evaluation import RESULTS_DIR
from app.services.ingestion import IngestionService
from app.services.query import QueryService


def get_results_dir() -> Path:
    return RESULTS_DIR


def get_ingest_service() -> IngestionService:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    return IngestionService(get_vector_store(), splitter)


def get_query_service() -> QueryService:
    return QueryService(get_vector_store(), get_llm())
