"""FastAPI: Qwen 4096 / cosine → документы → DeepSeek через ROUTER.AI."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from openai import APIError, APITimeoutError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from starlette.concurrency import run_in_threadpool

from simple_agent.answering import answer_question, validate_qwen_collection
from simple_agent.api.schemas import AnswerRequest, AnswerResponse
from simple_agent.api.ui import render_answer
from simple_agent.config import Settings, load_settings
from simple_agent.storage import create_client

logger = logging.getLogger(__name__)
UPSTREAM_ERRORS = (APIError, httpx.HTTPError, UnexpectedResponse, ResponseHandlingException)


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = settings or load_settings()
        client = await run_in_threadpool(create_client, application.state.settings)
        application.state.qdrant = client
        try:
            yield
        finally:
            await run_in_threadpool(client.close)

    application = FastAPI(
        title="Simple RAG Agent",
        description="Ответы DeepSeek по юридическим документам из Qwen-коллекции Qdrant.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/", response_class=FileResponse, include_in_schema=False)
    def index():
        return FileResponse(Path(__file__).with_name("index.html"))

    @application.get("/health", tags=["Состояние"])
    def health():
        return {"status": "ok"}

    @application.get("/ready", tags=["Состояние"])
    def readiness(request: Request):
        current = request.app.state.settings
        if not all(
            (
                current.qwen_url,
                current.qwen_api_key,
                current.qwen_model,
                current.deepseek_url,
                current.deepseek_api_key,
                current.deepseek_model,
            )
        ):
            raise HTTPException(503, "Не заполнены настройки Qwen или DeepSeek")
        try:
            validate_qwen_collection(request.app.state.qdrant, current)
        except (ValueError, *UPSTREAM_ERRORS) as error:
            logger.warning("Readiness failed: %s", type(error).__name__)
            raise HTTPException(
                503, "Qwen-коллекция недоступна или не настроена как 4096 / Cosine"
            ) from error
        return {"status": "ready"}

    @application.post(
        "/answer",
        response_model=AnswerResponse,
        tags=["Ответы"],
        responses={
            502: {"description": "Ошибка внешнего API или Qdrant"},
            503: {"description": "Неверная конфигурация или размерность векторов"},
            504: {"description": "Внешний API не ответил вовремя"},
        },
    )
    def answer(body: AnswerRequest, request: Request):
        # Обычный def выполняется FastAPI в thread pool: синхронные запросы
        # к Qdrant и моделям не блокируют основной цикл обработки HTTP.
        try:
            result = answer_question(
                settings=request.app.state.settings,
                client=request.app.state.qdrant,
                question=body.question,
                top_k=body.top_k,
                min_score=body.min_score,
            )
        except (APITimeoutError, httpx.TimeoutException) as error:
            logger.warning("Answer timed out: %s", type(error).__name__)
            raise HTTPException(504, "Внешний API не ответил вовремя") from error
        except UPSTREAM_ERRORS as error:
            logger.warning("Answer upstream failed: %s", type(error).__name__)
            raise HTTPException(502, "Не удалось получить данные от внешнего сервиса") from error
        except ValueError as error:
            logger.warning("Answer configuration failed: %s", type(error).__name__)
            raise HTTPException(
                503, "Проверь настройки моделей и Qwen-коллекцию 4096 / Cosine"
            ) from error
        return AnswerResponse(answer=result.text, sources=result.sources)

    @application.post("/answer/html", response_class=HTMLResponse, include_in_schema=False)
    def answer_html(body: AnswerRequest, request: Request):
        return HTMLResponse(render_answer(answer(body, request)))

    return application


app = create_app()
