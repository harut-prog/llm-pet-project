"""Контракты API: реранк пассажей по запросу."""
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RerankCandidate(BaseModel):
    """Пассаж-кандидат для реранка: id и текст."""

    model_config = ConfigDict(extra="forbid", strict=True)

    passage_id: NonEmptyStr
    text: NonEmptyStr


class RerankRequest(BaseModel):
    """Запрос реранка: вопрос + кандидаты В ПОРЯДКЕ РЕТРИВЕРА (BM25).

    Эндпоинт порядок не вычисляет и BM25 не считает: он переставляет голову списка
    (`RERANK_TOP`), хвост сохраняет как пришёл, а при fallback возвращает входной
    порядок целиком. Поэтому вызывающая сторона обязана передать уже отсортированный
    ретривером список — ровно так устроен офлайн-протокол (BM25 top-K).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    query: NonEmptyStr
    candidates: list[RerankCandidate] = Field(
        min_length=2,
        description="Кандидаты в порядке ретривера (BM25). При fallback этот порядок возвращается как есть.",
    )
    k: int | None = Field(default=None, gt=0, description="Сколько вернуть; по умолчанию все")

    @field_validator("candidates")
    @classmethod
    def _unique_passage_ids(cls, v: list[RerankCandidate]) -> list[RerankCandidate]:
        ids = [c.passage_id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("passage_id должны быть уникальными")
        return v

    @property
    def candidate_ids(self) -> list[str]:
        return [c.passage_id for c in self.candidates]


class RerankResponse(BaseModel):
    request_id: UUID = Field(default_factory=uuid4, description="Уникальный идентификатор запроса")
    ordered_ids: list[str] = Field(..., description="Итоговый порядок: сначала переставленный shortlist, затем хвост")
    reranker_version: str | None = Field(default=None, description="Версия реранкера")
    fallback_used: bool = Field(..., description="True, если ответ модели непригоден и вернулся порядок ретривера")
    fallback_reason: str | None = Field(default=None, description="Причина fallback")
    repaired: bool = Field(default=False, description="True, если неполный ответ модели достроен по правилу парсера")
    latency_ms: float = Field(..., description="Задержка обработки запроса, мс")
