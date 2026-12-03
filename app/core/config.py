from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr
    pinecone_api_key: SecretStr
    pinecone_index: str = "rag-index"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536  # must match embedding_model
    chat_model: str = "gpt-4o-mini"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    cors_origins: list[str] = ["*"]  # open for now; list real origins before deploying


@lru_cache
def get_settings() -> Settings:
    return Settings()
