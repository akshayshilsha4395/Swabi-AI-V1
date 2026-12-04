"""Public request and response schemas for bid analysis."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from app.capabilities.bid_analyzer.matching_schemas import OfferMatchReport
from app.capabilities.bid_analyzer.offer_schemas import NormalizedOffer
from app.capabilities.bid_analyzer.price_schemas import PriceComparison
from app.capabilities.bid_analyzer.ranking_schemas import RankedOffer, RankingPreferences
from app.capabilities.bid_analyzer.schemas import (
    EnquiryRequirementsSnapshot,
)

ANALYSIS_VERSION = "v1"


class BidAnalyzeRequest(BaseModel):
    enquiry_id: UUID
    preferences: RankingPreferences | None = None


class EnquirySummary(BaseModel):
    id: str
    title: str | None = None
    destination: str | None = None
    duration: str | None = None
    travel_date: str | None = None
    travel_date_end: str | None = None
    travelers: int | None = None
    adults: int | None = None
    children: int | None = None
    rooms: int | None = None
    budget: Decimal | None = None
    budget_currency: str | None = None
    requirements: EnquiryRequirementsSnapshot


class ExplanationStatus(StrEnum):
    GENERATED = "generated"
    UNAVAILABLE = "unavailable"
    SKIPPED = "skipped"


class BidExplanationReason(BaseModel):
    bid_id: str
    reason: str


class BidAnalyzeExplanation(BaseModel):
    status: ExplanationStatus
    summary: str | None = None
    recommendation: str | None = None
    bid_reasons: list[BidExplanationReason] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)


class BidAnalyzeMetadata(BaseModel):
    extraction_calls: int = 0
    explanation_calls: int = 0
    total_llm_calls: int = 0
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)


class BidAnalyzeResponse(BaseModel):
    success: bool = True
    enquiry_id: str
    analysis_version: str = ANALYSIS_VERSION
    total_bids: int
    analyzed_bids: int
    enquiry_summary: EnquirySummary
    extracted_offers: list[NormalizedOffer] = Field(default_factory=list)
    ranked_bids: list[RankedOffer] = Field(default_factory=list)
    recommended_bid_id: str | None = None
    close_call: bool = False
    price_comparison: PriceComparison
    requirement_comparison: list[OfferMatchReport] = Field(default_factory=list)
    explanation: BidAnalyzeExplanation
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    metadata: BidAnalyzeMetadata = Field(default_factory=BidAnalyzeMetadata)
    prompt_version: str
    request_id: str = ""
