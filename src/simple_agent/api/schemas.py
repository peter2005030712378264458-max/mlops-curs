"""Формат вопроса и ответа HTTP API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=-1, le=1)


class SourceResponse(BaseModel):
    reference: int
    chunk_id: str
    title: str
    slug: str
    edition: str
    document_id: str
    chunk_index: int | None
    cosine: float
    text: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
