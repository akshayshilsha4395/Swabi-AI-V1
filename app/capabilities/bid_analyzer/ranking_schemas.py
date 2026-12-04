"""Ranking result models (step 3.5)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RankingPreferences(BaseModel):
    # e.g. ["accommodation", "private_transport", "budget"], most important first
    priority: list[str] = Field(default_factory=list, max_length=6)
    budget_strict: bool = False  # over-budget bids are never recommended


class RankedOffer(BaseModel):
    bid_id: str
    vendor_name: str | None = None
    rank: int
    score: float | None = None  # 0-100 over the components that are known
    rank_value: float | None = None  # score shrunk toward 50 by confidence
    confidence: float = 0.0  # 0-1: share of the weighting backed by verified data
    components: dict[str, float | None] = Field(default_factory=dict)  # fit/price/vendor, 0-100
    eligible: bool = True
    ineligible_reasons: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)
    questions_for_vendor: list[str] = Field(default_factory=list)


class RankingResult(BaseModel):
    ranked: list[RankedOffer] = Field(default_factory=list)
    recommended_bid_id: str | None = None
    close_call: bool = False
    weights_used: dict[str, float] = Field(default_factory=dict)
    priorities_applied: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
