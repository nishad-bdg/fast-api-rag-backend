from functools import lru_cache

from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import get_settings


@lru_cache
def get_vector_store() -> VectorStore:
    """Pinecone store, creating the index on first use."""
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
