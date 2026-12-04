from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import UUID

from app.capabilities.bid_analyzer.api_schemas import BidAnalyzeRequest
from app.capabilities.bid_analyzer.matching_schemas import OfferMatchReport
from app.capabilities.bid_analyzer.offer_schemas import (
    ExtractionStatus,
    NormalizedOffer,
    PriceScope,
)
from app.capabilities.bid_analyzer.orchestrator import analyze
from app.capabilities.bid_analyzer.price_schemas import PriceBreakdown, PriceComparison
from app.capabilities.bid_analyzer.ranking_schemas import RankedOffer, RankingResult
from app.capabilities.bid_analyzer.schemas import (
    AnalysisInput,
    BidSnapshot,
    EnquirySnapshot,
    VendorSnapshot,
)

ENQUIRY_ID = UUID("40a5a05c-3da2-45ae-8ea4-b5cb13a74cb6")


def _analysis(*, with_bid: bool) -> AnalysisInput:
    return AnalysisInput(
        enquiry=EnquirySnapshot(
            id=str(ENQUIRY_ID),
            title="Weekend trip",
            destination="Srinagar",
        ),
        bids=(
            [
                BidSnapshot(
                    id="bid-1",
                    amount=Decimal("1000"),
                    currency="INR",
                    vendor=VendorSnapshot(company_name="Vendor 1"),
                )
            ]
            if with_bid
            else []
        ),
    )


def _comparison() -> PriceComparison:
    return PriceComparison(
        currency="INR",
        breakdowns=[
            PriceBreakdown(
                bid_id="bid-1",
                currency="INR",
                quoted_amount=Decimal("1000"),
                price_scope=PriceScope.TOTAL_GROUP,
                total_price=Decimal("1000"),
                comparable=True,
                price_rank=1,
            )
        ],
    )


def _ranking(*, eligible: bool = True) -> RankingResult:
    return RankingResult(
        ranked=[
            RankedOffer(
                bid_id="bid-1",
                vendor_name="Vendor 1",
                rank=1,
                score=80,
                confidence=0.8,
                eligible=eligible,
            )
        ],
        recommended_bid_id="bid-1" if eligible else None,
    )


def test_analyze_runs_pipeline_in_order_and_returns_explanation(monkeypatch):
    analysis = _analysis(with_bid=True)
    comparison = _comparison()
    ranking = _ranking()
    extracted = NormalizedOffer(bid_id="bid-1", status=ExtractionStatus.OK)
    matched = OfferMatchReport(
        bid_id="bid-1",
        extraction_status=ExtractionStatus.OK,
    )
    calls: list[str] = []
    explanation_facts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.fetch_analysis_input",
        lambda _jwt, _enquiry_id: calls.append("fetch") or analysis,
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.extract_offers",
        lambda _bids: (calls.append("extract") or [extracted], []),
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.match_offers",
        lambda _enquiry, _offers: calls.append("match") or [matched],
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.calculate_prices",
        lambda _enquiry, _bids, _offers, _reports: calls.append("prices") or comparison,
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.rank_offers",
        lambda _bids, _offers, _reports, _prices, _preferences: calls.append("rank") or ranking,
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.generate_explanation",
        lambda _facts: (
            calls.append("explain")
            or explanation_facts.append(_facts)
            or SimpleNamespace(
                summary="Bid 1 ranks first.",
                recommendation="The deterministic ranking identifies bid-1 as the top match.",
                bid_reasons=[
                    SimpleNamespace(bid_id="bid-1", reason="It has the top supplied score.")
                ],
            )
        ),
    )

    response = analyze("user-jwt", BidAnalyzeRequest(enquiry_id=ENQUIRY_ID))

    assert calls == ["fetch", "extract", "match", "prices", "rank", "explain"]
    assert response.recommended_bid_id == "bid-1"
    assert response.ranked_bids[0].bid_id == "bid-1"
    assert response.price_comparison.breakdowns[0].total_price == Decimal("1000")
    assert response.extracted_offers[0].bid_id == "bid-1"
    assert response.requirement_comparison[0].bid_id == "bid-1"
    assert response.explanation.status.value == "generated"
    assert response.explanation.bid_reasons[0].reason == "It has the top supplied score."
    assert response.metadata.extraction_calls == 1
    assert response.metadata.explanation_calls == 1
    assert set(response.metadata.stage_latency_ms) == {
        "fetch",
        "extraction",
        "matching",
        "pricing",
        "ranking",
        "explanation",
        "orchestration_total",
    }
    offer_facts = explanation_facts[0]["offers"][0]
    assert offer_facts["extracted_offer"] is not None
    assert offer_facts["requirement_matches"]["bid_id"] == "bid-1"
    assert offer_facts["price_comparison"]["total_price"] == "1000"

    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.generate_explanation",
        lambda _facts: None,
    )
    fallback = analyze("user-jwt", BidAnalyzeRequest(enquiry_id=ENQUIRY_ID))
    assert fallback.explanation.status.value == "unavailable"
    assert fallback.ranked_bids[0].bid_id == "bid-1"
    assert fallback.price_comparison.breakdowns[0].bid_id == "bid-1"


def test_no_eligible_input_bids_returns_without_running_analysis_or_explainer(monkeypatch):
    analysis = _analysis(with_bid=False)
    fetch = Mock(return_value=analysis)
    monkeypatch.setattr("app.capabilities.bid_analyzer.orchestrator.fetch_analysis_input", fetch)
    for name in (
        "extract_offers",
        "match_offers",
        "calculate_prices",
        "rank_offers",
        "generate_explanation",
    ):
        monkeypatch.setattr(
            f"app.capabilities.bid_analyzer.orchestrator.{name}",
            Mock(side_effect=AssertionError(f"{name} must not run")),
        )

    response = analyze("user-jwt", BidAnalyzeRequest(enquiry_id=ENQUIRY_ID))

    fetch.assert_called_once_with("user-jwt", str(ENQUIRY_ID))
    assert response.ranked_bids == []
    assert response.recommended_bid_id is None
    assert response.explanation.status.value == "skipped"
    assert any("No eligible bids" in warning for warning in response.warnings)


def test_no_ranked_bid_eligible_skips_explainer(monkeypatch):
    analysis = _analysis(with_bid=True)
    comparison = _comparison()
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.fetch_analysis_input",
        lambda _jwt, _enquiry_id: analysis,
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.extract_offers",
        lambda _bids: ([], []),
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.match_offers",
        lambda _enquiry, _offers: [],
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.calculate_prices",
        lambda _enquiry, _bids, _offers, _reports: comparison,
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.rank_offers",
        lambda _bids, _offers, _reports, _prices, _preferences: _ranking(eligible=False),
    )
    explainer = Mock(side_effect=AssertionError("ineligible bids must not be explained"))
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.generate_explanation", explainer
    )

    response = analyze("user-jwt", BidAnalyzeRequest(enquiry_id=ENQUIRY_ID))

    explainer.assert_not_called()
    assert response.explanation.status.value == "skipped"
