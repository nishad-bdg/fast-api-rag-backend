"""The only place that builds concrete clients."""

from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from app.config import get_settings
from app.services.ingestion import IngestionService
from app.services.query import QueryService


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    client = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
    if not client.has_index(settings.pinecone_index):
        client.create_index(
            name=settings.pinecone_index,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
    embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
    return PineconeVectorStore(index=client.Index(settings.pinecone_index), embedding=embeddings)


@lru_cache
def get_llm() -> BaseChatModel:
    settings = get_settings()
    return ChatOpenAI(model=settings.chat_model, temperature=0, api_key=settings.openai_api_key)


def get_ingest_service() -> IngestionService:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    return IngestionService(get_vector_store(), splitter)


def get_query_service() -> QueryService:
    return QueryService(get_vector_store(), get_llm())
