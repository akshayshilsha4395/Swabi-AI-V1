"""Orchestrate the existing deterministic bid-analysis stages and explanation."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from app.capabilities.bid_analyzer.api_schemas import (
    ANALYSIS_VERSION,
    BidAnalyzeExplanation,
    BidAnalyzeMetadata,
    BidAnalyzeRequest,
    BidAnalyzeResponse,
    BidExplanationReason,
    EnquirySummary,
    ExplanationStatus,
)
from app.capabilities.bid_analyzer.data_source import fetch_analysis_input
from app.capabilities.bid_analyzer.explanation import ExplanationOutput, generate_explanation
from app.capabilities.bid_analyzer.matching_schemas import OfferMatchReport
from app.capabilities.bid_analyzer.offer_extractor import extract_offers
from app.capabilities.bid_analyzer.offer_schemas import ExtractionStatus, NormalizedOffer
from app.capabilities.bid_analyzer.price_calculator import calculate_prices
from app.capabilities.bid_analyzer.price_schemas import PriceComparison, ScopeBasis
from app.capabilities.bid_analyzer.prompts import EXPLANATION_PROMPT_VERSION
from app.capabilities.bid_analyzer.ranking_engine import rank_offers
from app.capabilities.bid_analyzer.ranking_schemas import RankingPreferences, RankingResult
from app.capabilities.bid_analyzer.requirement_matcher import match_offers
from app.capabilities.bid_analyzer.schemas import AnalysisInput, EnquirySnapshot
from app.core.logging import get_logger

log = get_logger(__name__)


def _run_stage[T](stage: str, function: Callable[..., T], *args: Any) -> tuple[T, float]:
    started = time.perf_counter()
    try:
        result = function(*args)
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        log.info(
            "bid_analysis_stage_completed",
            extra={
                "event": "bid_analysis_stage_timing",
                "stage": stage,
                "latency_ms": duration_ms,
            },
        )
    return result, duration_ms


def _enquiry_summary(enquiry: EnquirySnapshot) -> EnquirySummary:
    return EnquirySummary(
        id=enquiry.id,
        title=enquiry.title,
        destination=enquiry.destination,
        duration=enquiry.duration,
        travel_date=enquiry.travel_date,
        travel_date_end=enquiry.travel_date_end,
        travelers=enquiry.travelers,
        adults=enquiry.adults,
        children=enquiry.children,
        rooms=enquiry.rooms,
        budget=enquiry.budget,
        budget_currency=enquiry.budget_currency,
        requirements=enquiry.requirements,
    )


def _response(
    analysis: AnalysisInput,
    offers: list[NormalizedOffer],
    reports: list[OfferMatchReport],
    comparison: PriceComparison,
    ranking: RankingResult,
    *,
    explanation: BidAnalyzeExplanation,
    warnings: list[str],
    stage_latency_ms: dict[str, float],
    explanation_calls: int,
) -> BidAnalyzeResponse:
    assumptions: list[str] = []
    if any(item.scope_basis == ScopeBasis.ASSUMED for item in comparison.breakdowns):
        assumptions.append(
            "Unspecified bid price scope was treated as the total for the whole group; "
            "confirm it with the vendor."
        )
    if analysis.enquiry.budget is not None and analysis.enquiry.budget_currency_assumed:
        assumptions.append("The enquiry budget currency is not provided by the API; INR assumed.")
    if any(bid.currency_assumed for bid in analysis.bids):
        assumptions.append("A bid currency was not provided; INR assumed for those bids.")

    extraction_calls = sum(item.status != ExtractionStatus.NO_CONTENT for item in offers)
    metadata = BidAnalyzeMetadata(
        extraction_calls=extraction_calls,
        explanation_calls=explanation_calls,
        total_llm_calls=extraction_calls + explanation_calls,
        stage_latency_ms=stage_latency_ms,
    )
    return BidAnalyzeResponse(
        success=True,
        enquiry_id=analysis.enquiry.id,
        analysis_version=ANALYSIS_VERSION,
        total_bids=analysis.total_bids_reported or len(analysis.bids),
        analyzed_bids=len(ranking.ranked),
        enquiry_summary=_enquiry_summary(analysis.enquiry),
        extracted_offers=offers,
        ranked_bids=ranking.ranked,
        recommended_bid_id=ranking.recommended_bid_id,
        close_call=ranking.close_call,
        price_comparison=comparison,
        requirement_comparison=reports,
        explanation=explanation,
        warnings=list(dict.fromkeys(warnings)),
        assumptions=assumptions,
        metadata=metadata,
        prompt_version=EXPLANATION_PROMPT_VERSION,
    )


def _explanation_facts(
    enquiry: EnquirySnapshot,
    offers: list[NormalizedOffer],
    reports: list[OfferMatchReport],
    comparison: PriceComparison,
    ranking: RankingResult,
) -> dict[str, Any]:
    offers_by_id = {offer.bid_id: offer for offer in offers}
    reports_by_id = {report.bid_id: report for report in reports}
    prices_by_id = {price.bid_id: price for price in comparison.breakdowns}
    return {
        "enquiry_requirements": enquiry.requirements.model_dump(mode="json"),
        "recommended_bid_id": ranking.recommended_bid_id,
        "close_call": ranking.close_call,
        "ranking_warnings": ranking.warnings,
        "offers": [
            {
                "bid_id": ranked.bid_id,
                "ranking": ranked.model_dump(mode="json"),
                "extracted_offer": (
                    offers_by_id[ranked.bid_id].offer.model_dump(mode="json")
                    if ranked.bid_id in offers_by_id
                    else None
                ),
                "extraction_status": (
                    offers_by_id[ranked.bid_id].status.value
                    if ranked.bid_id in offers_by_id
                    else "not_analyzed"
                ),
                "requirement_matches": (
                    reports_by_id[ranked.bid_id].model_dump(mode="json")
                    if ranked.bid_id in reports_by_id
                    else None
                ),
                "price_comparison": (
                    prices_by_id[ranked.bid_id].model_dump(mode="json")
                    if ranked.bid_id in prices_by_id
                    else None
                ),
            }
            for ranked in ranking.ranked
        ],
    }


def _explanation_result(
    generated: ExplanationOutput | None,
    ranking: RankingResult,
) -> BidAnalyzeExplanation:
    tradeoffs = [
        f"Bid {ranked.bid_id}: {tradeoff}"
        for ranked in ranking.ranked
        for tradeoff in ranked.trade_offs
    ]
    if generated is None:
        return BidAnalyzeExplanation(
            status=ExplanationStatus.UNAVAILABLE,
            tradeoffs=tradeoffs,
        )
    return BidAnalyzeExplanation(
        status=ExplanationStatus.GENERATED,
        summary=generated.summary,
        recommendation=generated.recommendation,
        bid_reasons=[
            BidExplanationReason(bid_id=reason.bid_id, reason=reason.reason)
            for reason in generated.bid_reasons
        ],
        tradeoffs=tradeoffs,
    )


def analyze(user_jwt: str, request: BidAnalyzeRequest) -> BidAnalyzeResponse:
    """Fetch, compare, rank, and explain bids for a caller-owned enquiry."""
    started = time.perf_counter()
    stage_latency_ms: dict[str, float] = {}
    analysis, stage_latency_ms["fetch"] = _run_stage(
        "fetch",
        fetch_analysis_input,
        user_jwt,
        str(request.enquiry_id),
    )
    if not analysis.bids:
        ranking = RankingResult(warnings=["No bids to rank."])
        comparison = PriceComparison(
            currency=analysis.enquiry.budget_currency or "INR",
            travelers=analysis.enquiry.travelers,
            budget=analysis.enquiry.budget,
            warnings=["Fewer than two bids have a comparable price."],
        )
        stage_latency_ms["orchestration_total"] = round((time.perf_counter() - started) * 1000, 2)
        return _response(
            analysis,
            [],
            [],
            comparison,
            ranking,
            explanation=BidAnalyzeExplanation(status=ExplanationStatus.SKIPPED),
            warnings=[
                *analysis.warnings,
                *ranking.warnings,
                *comparison.warnings,
                "No eligible bids were available to analyze.",
            ],
            stage_latency_ms=stage_latency_ms,
            explanation_calls=0,
        )

    (offers, extraction_warnings), stage_latency_ms["extraction"] = _run_stage(
        "extraction",
        extract_offers,
        analysis.bids,
    )
    reports, stage_latency_ms["matching"] = _run_stage(
        "matching",
        match_offers,
        analysis.enquiry,
        offers,
    )
    comparison, stage_latency_ms["pricing"] = _run_stage(
        "pricing",
        calculate_prices,
        analysis.enquiry,
        analysis.bids,
        offers,
        reports,
    )
    ranking, stage_latency_ms["ranking"] = _run_stage(
        "ranking",
        rank_offers,
        analysis.bids,
        offers,
        reports,
        comparison,
        request.preferences or RankingPreferences(),
    )

    warnings = [*analysis.warnings, *extraction_warnings, *comparison.warnings, *ranking.warnings]
    warnings.extend(f"Bid {item.bid_id}: {note}" for item in offers for note in item.notes)
    eligible = any(item.eligible for item in ranking.ranked)
    explanation_calls = 0
    if eligible:
        facts = _explanation_facts(analysis.enquiry, offers, reports, comparison, ranking)
        generated, stage_latency_ms["explanation"] = _run_stage(
            "explanation",
            generate_explanation,
            facts,
        )
        explanation_calls = 1
        explanation = _explanation_result(generated, ranking)
    else:
        explanation = BidAnalyzeExplanation(
            status=ExplanationStatus.SKIPPED,
            tradeoffs=[
                f"Bid {ranked.bid_id}: {tradeoff}"
                for ranked in ranking.ranked
                for tradeoff in ranked.trade_offs
            ],
        )

    stage_latency_ms["orchestration_total"] = round((time.perf_counter() - started) * 1000, 2)
    return _response(
        analysis,
        offers,
        reports,
        comparison,
        ranking,
        explanation=explanation,
        warnings=warnings,
        stage_latency_ms=stage_latency_ms,
        explanation_calls=explanation_calls,
    )
