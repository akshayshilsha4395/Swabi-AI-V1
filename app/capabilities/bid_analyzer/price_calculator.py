"""Step 3.4: deterministic price normalization and comparison. No LLM."""

from __future__ import annotations

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

from app.capabilities.bid_analyzer.matching_schemas import MatchResult, OfferMatchReport
from app.capabilities.bid_analyzer.offer_schemas import Availability, NormalizedOffer, PriceScope
from app.capabilities.bid_analyzer.price_schemas import (
    NegotiationNote,
    PriceBreakdown,
    PriceComparison,
    ScopeBasis,
)
from app.capabilities.bid_analyzer.schemas import BidSnapshot, EnquirySnapshot

_CENT = Decimal("0.01")
_HIGH_RATIO = Decimal("5")
_LOW_RATIO = Decimal("0.1")


def _q(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def reference_currency(enquiry: EnquirySnapshot, bids: list[BidSnapshot]) -> str:
    if enquiry.budget_currency:
        return enquiry.budget_currency
    counts = Counter(b.currency for b in bids if b.currency)
    return counts.most_common(1)[0][0] if counts else "INR"


def group_budget(enquiry: EnquirySnapshot, scope: PriceScope) -> Decimal | None:
    """Budget as a group total. The API does not say whether it is per person."""
    base = enquiry.budget if enquiry.budget is not None else enquiry.budget_max
    if base is None:
        return None
    if scope == PriceScope.PER_PERSON:
        return _q(base * enquiry.travelers) if enquiry.travelers else None
    return _q(base)


def price_bid(
    enquiry: EnquirySnapshot,
    bid: BidSnapshot,
    *,
    offer: NormalizedOffer | None,
    report: OfferMatchReport | None,
    currency: str,
    budget: Decimal | None,
) -> PriceBreakdown:
    warnings: list[str] = []
    risks: list[str] = []
    conditions = offer.offer.conditions if offer else None

    stated = conditions.price_scope if conditions else PriceScope.UNKNOWN
    if stated == PriceScope.UNKNOWN:
        scope, basis = PriceScope.TOTAL_GROUP, ScopeBasis.ASSUMED
        warnings.append("Price scope not stated by the vendor; treated as the total for the whole group.")
    else:
        scope, basis = stated, ScopeBasis.STATED

    travelers = enquiry.travelers
    amount = bid.amount
    total = per_person = None
    if amount is not None:
        if scope == PriceScope.PER_PERSON:
            per_person = _q(amount)
            if travelers:
                total = _q(amount * travelers)
            else:
                warnings.append("Traveler count unknown; the group total cannot be calculated.")
        else:
            total = _q(amount)
            if travelers:
                per_person = _q(amount / travelers)
            else:
                warnings.append("Traveler count unknown; the per-person price cannot be calculated.")

    if bid.currency != currency:
        warnings.append(f"Quoted in {bid.currency}, not {currency}; not converted or compared.")
    comparable = total is not None and bid.currency == currency

    if bid.original_amount is not None and amount is not None and bid.original_amount != amount:
        warnings.append(f"Quoted amount differs from the original amount ({bid.original_amount}).")

    delta = over = None
    if comparable and budget is not None and budget > 0:
        delta = _q(total - budget)
        over = delta > 0
        ratio = total / budget
        if ratio > _HIGH_RATIO:
            warnings.append(f"Total is {ratio:.1f}x the budget; verify the quoted amount.")
        elif ratio < _LOW_RATIO:
            warnings.append("Total is far below the budget; verify the quoted amount.")

    taxes = conditions.taxes.status if conditions else Availability.UNKNOWN
    if taxes == Availability.EXCLUDED:
        risks.append("Taxes are excluded; the final price will be higher.")
    if offer and offer.offer.flights.status == Availability.EXCLUDED:
        risks.append("Airfare is not included in this price.")

    missing: list[str] = []
    unverified: list[str] = []
    if report:
        missing = [m.requirement for m in report.matches if m.result == MatchResult.MISMATCH]
        unverified = [
            m.requirement
            for m in report.matches
            if m.result == MatchResult.UNKNOWN or m.unverified
        ]

    negotiation = None
    if bid.has_negotiation:
        last = bid.negotiation_history[-1] if bid.negotiation_history else None
        negotiation = NegotiationNote(
            negotiation_status=bid.negotiation_status,
            latest_amount=last.amount if last else bid.negotiation_amount,
            proposed_by=last.proposed_by if last else None,
            latest_event_status=last.status if last else None,
        )

    return PriceBreakdown(
        bid_id=bid.id,
        vendor_name=bid.vendor.company_name,
        currency=bid.currency,
        quoted_amount=amount,
        price_scope=scope,
        scope_basis=basis,
        travelers=travelers,
        total_price=total,
        price_per_person=per_person,
        comparable=comparable,
        budget=budget,
        budget_delta=delta,
        over_budget=over,
        taxes=taxes,
        cost_risks=risks,
        missing_requested_services=missing,
        unverified_services=unverified,
        negotiation=negotiation,
        warnings=warnings,
    )


def calculate_prices(
    enquiry: EnquirySnapshot,
    bids: list[BidSnapshot],
    offers: list[NormalizedOffer],
    reports: list[OfferMatchReport],
    *,
    budget_scope: PriceScope = PriceScope.TOTAL_GROUP,
) -> PriceComparison:
    offers_by_id = {o.bid_id: o for o in offers}
    reports_by_id = {r.bid_id: r for r in reports}
    currency = reference_currency(enquiry, bids)
    budget = group_budget(enquiry, budget_scope)

    items = [
        price_bid(
            enquiry,
            bid,
            offer=offers_by_id.get(bid.id),
            report=reports_by_id.get(bid.id),
            currency=currency,
            budget=budget,
        )
        for bid in bids
    ]

    ranked = sorted((i for i in items if i.comparable), key=lambda i: i.total_price)
    if ranked:
        lowest = ranked[0].total_price
        for item in ranked:
            item.price_rank = 1 + sum(1 for o in ranked if o.total_price < item.total_price)
            item.diff_from_lowest = _q(item.total_price - lowest)
            if lowest > 0:
                item.diff_from_lowest_pct = _q((item.total_price - lowest) / lowest * 100)

    warnings: list[str] = []
    if budget is not None:
        warnings.append("Enquiry budget scope is not stated by the API; treated as the group total.")
    if len(ranked) < 2:
        warnings.append("Fewer than two bids have a comparable price.")

    return PriceComparison(
        currency=currency,
        travelers=enquiry.travelers,
        budget=budget,
        budget_scope_assumed=budget is not None,
        breakdowns=items,
        lowest_total_bid_id=ranked[0].bid_id if ranked else None,
        highest_total_bid_id=ranked[-1].bid_id if ranked else None,
        warnings=warnings,
    )