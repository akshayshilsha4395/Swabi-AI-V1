"""Grounded natural-language explanations for deterministic bid rankings."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.capabilities.bid_analyzer.prompts import EXPLANATION_SYSTEM_PROMPT
from app.core.exceptions import AIProviderError, AITimeoutError, AIValidationError
from app.core.logging import get_logger
from app.llm.gateway import LLMGateway

log = get_logger(__name__)


class BidReason(BaseModel):
    bid_id: str
    reason: str = Field(min_length=1, max_length=240)

    @field_validator("reason")
    @classmethod
    def require_single_line(cls, value: str) -> str:
        value = value.strip()
        if not value or "\n" in value or "\r" in value:
            raise ValueError("bid reason must be a non-empty single line")
        return value


class ExplanationOutput(BaseModel):
    summary: str = Field(min_length=1, max_length=500)
    recommendation: str | None = Field(default=None, max_length=240)
    bid_reasons: list[BidReason] = Field(max_length=10)

    @field_validator("summary")
    @classmethod
    def trim_summary(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("summary must not be blank")
        return value

    @field_validator("recommendation")
    @classmethod
    def require_single_line_recommendation(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or "\n" in value or "\r" in value:
            raise ValueError("recommendation must be a non-empty single line")
        return value


_gateway: LLMGateway | None = None


def _get_gateway() -> LLMGateway:
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway


def generate_explanation(
    ranking_facts: dict[str, Any],
    *,
    gateway: LLMGateway | None = None,
) -> ExplanationOutput | None:
    """Generate an explanation, falling back to no explanation on AI failures."""
    offers = ranking_facts.get("offers")
    if not isinstance(offers, list):
        raise ValueError("ranking facts must contain an offers list")
    bid_ids = [
        offer["bid_id"]
        for offer in offers
        if isinstance(offer, dict) and isinstance(offer.get("bid_id"), str)
    ]
    if len(bid_ids) != len(offers):
        raise ValueError("every ranking fact offer must have a string bid_id")

    prompt = json.dumps(
        ranking_facts,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    try:
        result = (gateway or _get_gateway()).generate_structured_sync(
            prompt=prompt,
            response_model=ExplanationOutput,
            system=EXPLANATION_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=900,
        )
    except (AIProviderError, AITimeoutError, AIValidationError) as exc:
        log.warning(
            "bid_explanation_failed",
            extra={"event": "bid_explanation_failed", "error_type": type(exc).__name__},
        )
        return None

    returned_ids = [reason.bid_id for reason in result.bid_reasons]
    if len(returned_ids) != len(bid_ids) or set(returned_ids) != set(bid_ids):
        log.warning(
            "bid_explanation_invalid_bid_ids",
            extra={"event": "bid_explanation_invalid_bid_ids"},
        )
        return None
    if ranking_facts.get("recommended_bid_id") is None and result.recommendation is not None:
        log.warning(
            "bid_explanation_added_recommendation",
            extra={"event": "bid_explanation_added_recommendation"},
        )
        return None
    return result
