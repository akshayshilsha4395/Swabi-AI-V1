from __future__ import annotations

from decimal import Decimal as D

import pytest

from app.capabilities.bid_analyzer.matching_schemas import MatchResult as M
from app.capabilities.bid_analyzer.matching_schemas import OfferMatchReport, RequirementMatch
from app.capabilities.bid_analyzer.offer_schemas import ExtractionStatus, NormalizedOffer
from app.capabilities.bid_analyzer.price_calculator import calculate_prices
from app.capabilities.bid_analyzer.ranking_engine import rank_offers
from app.capabilities.bid_analyzer.ranking_schemas import RankingPreferences
from app.capabilities.bid_analyzer.schemas import BidSnapshot, EnquirySnapshot, VendorSnapshot


def _enquiry():
    return EnquirySnapshot(id="e1", travelers=2, budget=D("92000"), budget_currency="INR")


def _bid(bid_id, amount, rating=None):
    return BidSnapshot(
        id=bid_id,
        amount=D(str(amount)),
        currency="INR",
        vendor=VendorSnapshot(company_name=bid_id, rating=rating),
    )


def _report(bid_id, **results):
    return OfferMatchReport(
        bid_id=bid_id,
        extraction_status=ExtractionStatus.OK,
        matches=[
            RequirementMatch(
                requirement=req, customer_asked="x", result=res, reason=f"{req} reason"
            )
            for req, res in results.items()
        ],
    )


def _rank(bids, reports, offers=(), **prefs):
    comparison = calculate_prices(_enquiry(), bids, list(offers), reports)
    return rank_offers(bids, list(offers), reports, comparison, RankingPreferences(**prefs))


ALL_MATCH = dict(accommodation=M.MATCH, transport=M.MATCH, meals=M.MATCH)


def test_cheapest_bid_with_poor_fit_does_not_win():
    bids = [_bid("A", 75000), _bid("B", 60000), _bid("C", 85000)]
    reports = [
        _report("A", **ALL_MATCH),
        _report("B", accommodation=M.MISMATCH, transport=M.UNKNOWN, meals=M.UNKNOWN),
        _report("C", **ALL_MATCH),
    ]
    result = _rank(bids, reports)
    assert [o.bid_id for o in result.ranked] == ["A", "C", "B"]
    assert result.recommended_bid_id == "A"
    assert result.close_call is True  # A and C are within 3 points


def test_unscored_eligible_bid_ranks_after_scored_bids():
    bids = [_bid("unscored", 0), _bid("scored", 75000)]
    reports = [_report("unscored"), _report("scored", **ALL_MATCH)]

    result = _rank(bids, reports)

    by_id = {offer.bid_id: offer for offer in result.ranked}
    assert by_id["unscored"].eligible is True
    assert by_id["unscored"].rank_value is None
    assert result.ranked[0].bid_id == "scored"
    assert result.ranked[1].bid_id == "unscored"


def test_unknown_is_not_scored_as_a_negative_but_lowers_confidence():
    solid = _rank([_bid("A", 75000)], [_report("A", **ALL_MATCH)]).ranked[0]
    vague = _rank(
        [_bid("D", 75000)],
        [_report("D", accommodation=M.UNKNOWN, transport=M.UNKNOWN, meals=M.UNKNOWN)],
    ).ranked[0]
    assert vague.components["fit"] is None
    assert vague.confidence < solid.confidence


def test_low_confidence_bid_is_not_recommended():
    result = _rank(
        [_bid("D", 50000)],
        [_report("D", accommodation=M.UNKNOWN, transport=M.UNKNOWN, meals=M.UNKNOWN)],
    )
    assert result.recommended_bid_id is None
    assert any("Not enough verified information" in w for w in result.warnings)


def test_priorities_change_the_order():
    bids = [_bid("X", 75000), _bid("Y", 75000)]
    reports = [
        _report("X", accommodation=M.MATCH, meals=M.MISMATCH),
        _report("Y", accommodation=M.MISMATCH, meals=M.MATCH),
    ]
    by_accommodation = _rank(bids, reports, priority=["accommodation"])
    by_meals = _rank(bids, reports, priority=["meals"])
    assert by_accommodation.ranked[0].bid_id == "X"
    assert by_meals.ranked[0].bid_id == "Y"
    assert by_accommodation.priorities_applied == ["accommodation"]


def test_budget_priority_boosts_price_weight_and_unknown_keys_warn():
    result = _rank([_bid("A", 75000)], [_report("A", **ALL_MATCH)], priority=["budget", "colour"])
    assert result.weights_used["price"] == pytest.approx(0.9)
    assert any("colour" in w for w in result.warnings)


def test_strict_budget_makes_over_budget_bid_ineligible():
    bids = [_bid("P", 100000), _bid("Q", 90000)]
    reports = [_report("P", **ALL_MATCH), _report("Q", **ALL_MATCH)]
    result = _rank(bids, reports, budget_strict=True)
    p = next(o for o in result.ranked if o.bid_id == "P")
    assert p.eligible is False and "over_budget" in p.ineligible_reasons
    assert result.ranked[-1].bid_id == "P"
    assert result.recommended_bid_id == "Q"


def test_over_budget_without_strict_only_penalizes_the_price_score():
    bids = [_bid("P", 100000), _bid("Q", 90000)]
    reports = [_report("P", **ALL_MATCH), _report("Q", **ALL_MATCH)]
    result = _rank(bids, reports)
    p = next(o for o in result.ranked if o.bid_id == "P")
    assert p.eligible is True
    assert p.components["price"] == pytest.approx(72.0)


def test_zero_rating_is_unknown_and_real_rating_is_scored():
    result = _rank(
        [_bid("A", 75000, rating=0.0), _bid("B", 80000, rating=4.5)],
        [_report("A", **ALL_MATCH), _report("B", **ALL_MATCH)],
    )
    by_id = {o.bid_id: o for o in result.ranked}
    assert by_id["A"].components["vendor"] is None
    assert by_id["B"].components["vendor"] == pytest.approx(90.0)
    assert "Vendor rated 4.5/5." in by_id["B"].strengths


def test_narrative_lists_strengths_trade_offs_and_questions():
    bids = [_bid("A", 75000), _bid("B", 85000)]
    reports = [
        _report("A", accommodation=M.MATCH, transport=M.UNKNOWN),
        _report("B", accommodation=M.MATCH, transport=M.MISMATCH),
    ]
    result = _rank(bids, reports)
    a = next(o for o in result.ranked if o.bid_id == "A")
    b = next(o for o in result.ranked if o.bid_id == "B")
    assert "Lowest price among the comparable bids." in a.strengths
    assert any("Transport" in q or "transport" in q for q in a.questions_for_vendor)
    assert any("does not meet your request" in t for t in b.trade_offs)
    assert any("more than the cheapest" in t for t in b.trade_offs)


def test_failed_extraction_is_ineligible():
    bids = [_bid("A", 75000)]
    offers = [NormalizedOffer(bid_id="A", status=ExtractionStatus.FAILED)]
    result = _rank(bids, [_report("A", transport=M.UNKNOWN)], offers=offers)
    assert result.ranked[0].eligible is False
    assert "offer_details_unavailable" in result.ranked[0].ineligible_reasons
    assert result.recommended_bid_id is None


def test_scores_are_bounded_and_no_bids_is_handled():
    bids = [_bid("A", 75000), _bid("B", 60000)]
    result = _rank(bids, [_report("A", **ALL_MATCH), _report("B", **ALL_MATCH)])
    for offer in result.ranked:
        assert 0 <= offer.score <= 100 and 0 <= offer.confidence <= 1
    empty = rank_offers([], [], [], calculate_prices(_enquiry(), [], [], []))
    assert empty.ranked == [] and "No bids to rank." in empty.warnings
