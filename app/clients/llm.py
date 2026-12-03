from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.core.config import get_settings


@lru_cache
def get_llm() -> BaseChatModel:
    settings = get_settings()
    return ChatOpenAI(model=settings.chat_model, temperature=0, api_key=settings.openai_api_key)
