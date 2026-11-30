"""Price calculation result models (step 3.4)."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field

from app.capabilities.bid_analyzer.offer_schemas import Availability, PriceScope


class ScopeBasis(StrEnum):
    STATED = "stated"  # the vendor said per person / total
    ASSUMED = "assumed"  # not stated; treated as the group total


class NegotiationNote(BaseModel):
    negotiation_status: str | None = None
    latest_amount: Decimal | None = None
    proposed_by: str | None = None
    latest_event_status: str | None = None
    used_for_pricing: bool = False  # a counter-offer is never treated as the price


class PriceBreakdown(BaseModel):
    bid_id: str
    vendor_name: str | None = None
    currency: str | None = None
    quoted_amount: Decimal | None = None
    price_scope: PriceScope = PriceScope.TOTAL_GROUP  # scope actually used
    scope_basis: ScopeBasis = ScopeBasis.ASSUMED
    travelers: int | None = None
    total_price: Decimal | None = None
    price_per_person: Decimal | None = None
    comparable: bool = False
    budget: Decimal | None = None
    budget_delta: Decimal | None = None  # total - budget; positive = over budget
    over_budget: bool | None = None
    price_rank: int | None = None  # 1 = cheapest comparable total
    diff_from_lowest: Decimal | None = None
    diff_from_lowest_pct: Decimal | None = None
    taxes: Availability = Availability.UNKNOWN
    cost_risks: list[str] = Field(default_factory=list)
    missing_requested_services: list[str] = Field(default_factory=list)
    unverified_services: list[str] = Field(default_factory=list)
    negotiation: NegotiationNote | None = None
    warnings: list[str] = Field(default_factory=list)


class PriceComparison(BaseModel):
    currency: str
    travelers: int | None = None
    budget: Decimal | None = None  # group total used for comparison
    budget_scope_assumed: bool = True
    breakdowns: list[PriceBreakdown] = Field(default_factory=list)
    lowest_total_bid_id: str | None = None
    highest_total_bid_id: str | None = None
    warnings: list[str] = Field(default_factory=list)