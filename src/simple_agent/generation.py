"""DeepSeek через OpenAI-совместимый API ROUTER.AI."""

from langchain_openai import ChatOpenAI

from simple_agent.config import Settings


def create_chat_model(settings: Settings) -> ChatOpenAI:
    if not all((settings.deepseek_url, settings.deepseek_api_key, settings.deepseek_model)):
        raise ValueError("Заполни DEEPSEEK_API_URL, DEEPSEEK_API_KEY и DEEPSEEK_MODEL в .env")
    return ChatOpenAI(
        model=settings.deepseek_model,
        base_url=settings.deepseek_url,
        api_key=settings.deepseek_api_key,
        temperature=0,
        max_tokens=2048,
        timeout=60,
        max_retries=2,
        use_responses_api=False,
    )
