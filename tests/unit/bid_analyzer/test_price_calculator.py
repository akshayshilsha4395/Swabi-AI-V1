from __future__ import annotations

from decimal import Decimal as D

from app.capabilities.bid_analyzer.matching_schemas import (
    MatchResult,
    OfferMatchReport,
    RequirementMatch,
)
from app.capabilities.bid_analyzer.offer_schemas import (
    ExtractedOffer,
    ExtractionStatus,
    NormalizedOffer,
    PriceScope,
    ServiceItem,
)
from app.capabilities.bid_analyzer.price_calculator import calculate_prices
from app.capabilities.bid_analyzer.price_schemas import ScopeBasis
from app.capabilities.bid_analyzer.schemas import (
    BidSnapshot,
    EnquirySnapshot,
    NegotiationEvent,
    VendorSnapshot,
)


def _enquiry(**kw):
    base = dict(id="e1", travelers=2, budget=D("92000"), budget_currency="INR")
    base.update(kw)
    return EnquirySnapshot(**base)


def _bid(bid_id="b1", amount="75000", **kw):
    base = dict(
        id=bid_id, amount=D(amount), currency="INR", vendor=VendorSnapshot(company_name=bid_id)
    )
    base.update(kw)
    return BidSnapshot(**base)


def _offer(bid_id, scope=PriceScope.UNKNOWN, taxes="unknown", flights="unknown"):
    offer = ExtractedOffer()
    offer.conditions.price_scope = scope
    offer.conditions.taxes = ServiceItem(status=taxes, evidence="x")
    offer.flights = ServiceItem(status=flights, evidence="x")
    return NormalizedOffer(bid_id=bid_id, status=ExtractionStatus.OK, offer=offer)


def _calc(enquiry, bids, offers=(), reports=(), **kw):
    return calculate_prices(enquiry, bids, list(offers), list(reports), **kw)


def test_plan_example_total_scope():
    out = _calc(
        _enquiry(),
        [_bid("A", "75000"), _bid("B", "85000")],
        [_offer("A", PriceScope.TOTAL_GROUP), _offer("B", PriceScope.TOTAL_GROUP)],
    )
    a, b = out.breakdowns
    assert (a.total_price, a.price_per_person) == (D("75000.00"), D("37500.00"))
    assert (b.total_price, b.price_per_person) == (D("85000.00"), D("42500.00"))
    assert a.scope_basis == ScopeBasis.STATED
    assert (a.price_rank, b.price_rank) == (1, 2)
    assert b.diff_from_lowest == D("10000.00") and b.diff_from_lowest_pct == D("13.33")
    assert out.lowest_total_bid_id == "A" and out.highest_total_bid_id == "B"


def test_per_person_scope_is_multiplied_by_travelers():
    out = _calc(_enquiry(), [_bid("A", "37500")], [_offer("A", PriceScope.PER_PERSON)])
    item = out.breakdowns[0]
    assert item.total_price == D("75000.00") and item.price_per_person == D("37500.00")


def test_unstated_scope_is_assumed_total_and_flagged():
    item = _calc(_enquiry(), [_bid()]).breakdowns[0]
    assert item.scope_basis == ScopeBasis.ASSUMED
    assert item.price_scope == PriceScope.TOTAL_GROUP
    assert any("not stated" in w for w in item.warnings)


def test_rounding_is_half_up_to_cents():
    item = _calc(_enquiry(travelers=3), [_bid(amount="100000")]).breakdowns[0]
    assert item.price_per_person == D("33333.33")


def test_missing_travelers_blocks_unknowable_figures():
    out = _calc(
        _enquiry(travelers=None), [_bid("A", "50000")], [_offer("A", PriceScope.PER_PERSON)]
    )
    item = out.breakdowns[0]
    assert item.total_price is None and item.comparable is False
    assert item.price_per_person == D("50000.00")


def test_other_currency_is_never_converted_or_compared():
    out = _calc(_enquiry(), [_bid("A", "75000"), _bid("B", "900", currency="USD")])
    a, b = out.breakdowns
    assert b.comparable is False and b.price_rank is None
    assert any("not converted" in w for w in b.warnings)
    assert a.price_rank == 1


def test_budget_delta_and_over_budget():
    out = _calc(_enquiry(), [_bid("A", "75000"), _bid("B", "100000")])
    a, b = out.breakdowns
    assert (a.over_budget, a.budget_delta) == (False, D("-17000.00"))
    assert (b.over_budget, b.budget_delta) == (True, D("8000.00"))


def test_budget_is_the_group_total_and_not_flagged_as_assumed():
    out = _calc(_enquiry(), [_bid("A", "150000")])
    assert out.budget == D("92000.00")
    assert out.breakdowns[0].over_budget is True
    assert not any("budget scope" in w for w in out.warnings)


def test_implausible_amount_is_flagged_not_dropped():
    item = _calc(_enquiry(), [_bid("A", "900000")]).breakdowns[0]
    assert item.comparable is True
    assert any("verify the quoted amount" in w for w in item.warnings)


def test_excluded_taxes_and_airfare_are_listed_as_cost_risks():
    out = _calc(_enquiry(), [_bid("A")], [_offer("A", taxes="excluded", flights="excluded")])
    risks = out.breakdowns[0].cost_risks
    assert any("Taxes are excluded" in r for r in risks)
    assert any("Airfare" in r for r in risks)


def test_missing_and_unverified_services_come_from_matching():
    report = OfferMatchReport(
        bid_id="A",
        extraction_status=ExtractionStatus.OK,
        matches=[
            RequirementMatch(
                requirement="transport", customer_asked="x", result=MatchResult.MISMATCH, reason="r"
            ),
            RequirementMatch(
                requirement="activities", customer_asked="x", result=MatchResult.UNKNOWN, reason="r"
            ),
            RequirementMatch(
                requirement="meals", customer_asked="x", result=MatchResult.MATCH, reason="r"
            ),
        ],
    )
    item = _calc(_enquiry(), [_bid("A")], reports=[report]).breakdowns[0]
    assert item.missing_requested_services == ["transport"]
    assert item.unverified_services == ["activities"]


def test_counter_offer_is_recorded_but_never_used_as_the_price():
    bid = _bid(
        "A",
        "75000",
        has_negotiation=True,
        negotiation_status="customer_countered",
        negotiation_history=[
            NegotiationEvent(proposed_by="vendor", amount=D("80000"), status="pending"),
            NegotiationEvent(proposed_by="customer", amount=D("70000"), status="pending"),
        ],
    )
    item = _calc(_enquiry(), [bid]).breakdowns[0]
    assert item.total_price == D("75000.00")
    assert item.negotiation.latest_amount == D("70000")
    assert item.negotiation.proposed_by == "customer"
    assert item.negotiation.used_for_pricing is False


def test_amount_differing_from_original_is_noted():
    item = _calc(_enquiry(), [_bid("A", "75000", original_amount=D("80000"))]).breakdowns[0]
    assert any("original amount" in w for w in item.warnings)


def test_single_comparable_bid_adds_a_comparison_warning():
    out = _calc(_enquiry(), [_bid("A")])
    assert any("Fewer than two" in w for w in out.warnings)
    assert out.breakdowns[0].price_rank == 1
