"""Эмбеддинги Qwen через OpenAI-совместимый API и LangChain."""

from langchain_core.embeddings import Embeddings

from simple_agent.config import Settings


def create_embeddings(settings: Settings, batch_size: int = 64) -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    if not all((settings.qwen_url, settings.qwen_api_key, settings.qwen_model)):
        raise ValueError("Заполни QWEN_API_URL, QWEN_API_KEY и QWEN_MODEL в .env")
    return OpenAIEmbeddings(
        model=settings.qwen_model,
        base_url=settings.qwen_url,
        api_key=settings.qwen_api_key,
        check_embedding_ctx_length=False,
        chunk_size=batch_size,
        model_kwargs={"encoding_format": "float"},
    )
