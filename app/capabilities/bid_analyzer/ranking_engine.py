"""Step 3.5: deterministic, preference-aware ranking. No LLM.

Unknown information lowers confidence; it is never scored as a negative.
"""

from __future__ import annotations

from decimal import Decimal

from app.capabilities.bid_analyzer.matching_schemas import MatchResult, OfferMatchReport
from app.capabilities.bid_analyzer.offer_schemas import ExtractionStatus, NormalizedOffer
from app.capabilities.bid_analyzer.price_schemas import PriceBreakdown, PriceComparison
from app.capabilities.bid_analyzer.ranking_schemas import (
    RankedOffer,
    RankingPreferences,
    RankingResult,
)
from app.capabilities.bid_analyzer.schemas import BidSnapshot

DEFAULT_WEIGHTS = {"fit": 0.5, "price": 0.3, "vendor": 0.2}
NEUTRAL = 50.0
MIN_CONFIDENCE_TO_RECOMMEND = 0.4
CLOSE_CALL_POINTS = 3.0
OVER_BUDGET_PRICE_FACTOR = 0.8
_POSITION_BOOST = (3.0, 2.5, 2.0)
_DEFAULT_BOOST = 1.5

_FIT_POINTS = {MatchResult.MATCH: 1.0, MatchResult.PARTIAL: 0.5, MatchResult.MISMATCH: 0.0}
_PRICE_KEYS = {"budget", "price", "cost"}
_REQUIREMENT_KEYS = {
    "accommodation": "accommodation",
    "stay": "accommodation",
    "transport": "transport",
    "private_transport": "transport",
    "meals": "meals",
    "activities": "activities",
    "guide": "guide",
}
_QUESTIONS = {
    "accommodation": "Which hotel or property, and what star rating, is included?",
    "transport": "Is transport included, and what type of vehicle (private or shared)?",
    "meals": "Which meals are included?",
    "activities": "Are the activities you requested included?",
    "guide": "Is a tour guide included, and in which language?",
}


#  preferences


def _parse_priorities(priority: list[str]) -> tuple[dict[str, float], float, list[str], list[str]]:
    requirement_boost: dict[str, float] = {}
    price_boost = 1.0
    applied: list[str] = []
    ignored: list[str] = []
    for position, raw in enumerate(priority):
        key = raw.strip().casefold()
        boost = _POSITION_BOOST[position] if position < len(_POSITION_BOOST) else _DEFAULT_BOOST
        if key in _PRICE_KEYS:
            price_boost = max(price_boost, boost)
            applied.append("budget")
        elif key in _REQUIREMENT_KEYS:
            requirement = _REQUIREMENT_KEYS[key]
            requirement_boost[requirement] = max(requirement_boost.get(requirement, 1.0), boost)
            applied.append(requirement)
        else:
            ignored.append(raw)
    return requirement_boost, price_boost, applied, ignored


#  components


def _fit(
    report: OfferMatchReport | None, boost: dict[str, float]
) -> tuple[float | None, float | None]:
    """Return (fit score 0-100 or None, coverage 0-1 or None when not applicable)."""
    if report is None or not report.matches:
        return None, None
    total = known = points = 0.0
    for match in report.matches:
        weight = boost.get(match.requirement, 1.0)
        total += weight
        value = _FIT_POINTS.get(match.result)
        if value is None:  # unknown: not scored, lowers coverage
            continue
        share = 0.5 if match.unverified else 1.0
        known += weight * share
        points += weight * share * value
    score = points / known * 100 if known > 0 else None
    return score, known / total


def _price_score(item: PriceBreakdown, lowest: Decimal | None, strict: bool) -> float | None:
    if not item.comparable or not item.total_price or not lowest:
        return None
    score = float(lowest / item.total_price) * 100
    if item.over_budget and not strict:
        score *= OVER_BUDGET_PRICE_FACTOR
    return score


def _price_coverage(item: PriceBreakdown) -> float:
    if not item.comparable:
        return 0.0
    coverage = 1.0
    if any("verify the quoted amount" in w for w in item.warnings):
        coverage *= 0.5
    return coverage


def _vendor_score(bid: BidSnapshot) -> float | None:
    rating = bid.vendor.rating
    if rating is None or rating <= 0:  # 0.00 means no reviews yet
        return None
    return min(rating, 5.0) / 5 * 100


# narrative


def _label(requirement: str) -> str:
    return requirement.capitalize()


def _money(currency: str | None, amount: Decimal) -> str:
    return f"{currency or ''} {amount:,.2f}".strip()


def _narrative(
    bid: BidSnapshot,
    report: OfferMatchReport | None,
    item: PriceBreakdown,
    offer: NormalizedOffer | None,
    comparable_count: int,
) -> tuple[list[str], list[str], list[str]]:
    strengths: list[str] = []
    trade_offs: list[str] = []
    questions: list[str] = []

    for match in report.matches if report else []:
        label = _label(match.requirement)
        detail = match.vendor_offers or match.reason
        if match.result == MatchResult.MATCH:
            strengths.append(f"{label} meets your request ({detail}).")
        elif match.result == MatchResult.PARTIAL:
            trade_offs.append(f"{label} only partly meets your request: {match.reason}.")
        elif match.result == MatchResult.MISMATCH:
            trade_offs.append(f"{label} does not meet your request: {match.reason}.")
        if match.result == MatchResult.UNKNOWN or match.unverified:
            questions.append(
                _QUESTIONS.get(match.requirement, f"Please confirm {match.requirement}.")
            )

    if item.comparable:
        if item.price_rank == 1 and comparable_count >= 2:
            strengths.append("Lowest price among the comparable bids.")
        elif item.diff_from_lowest and item.diff_from_lowest > 0:
            trade_offs.append(
                f"Costs {_money(item.currency, item.diff_from_lowest)} "
                f"({item.diff_from_lowest_pct}%) more than the cheapest comparable bid."
            )
        if item.over_budget is False:
            strengths.append("Within your budget.")
        elif item.over_budget:
            trade_offs.append(f"Over your budget by {_money(item.currency, item.budget_delta)}.")
    else:
        trade_offs.append("Price could not be compared with the other bids.")

    trade_offs.extend(item.cost_risks)
    trade_offs.extend(w for w in item.warnings if "verify the quoted amount" in w)

    rating = bid.vendor.rating
    if rating is not None and rating >= 4.0:
        strengths.append(f"Vendor rated {rating:.1f}/5.")

    if item.negotiation is not None:
        questions.append("A counter-offer is open on this bid; please confirm the final price.")

    if offer is not None and offer.has_pdf_itinerary:
        questions.append(
            "A PDF itinerary was attached but not analyzed; please review it directly."
        )

    return strengths, trade_offs, list(dict.fromkeys(questions))


#  ranking


def rank_offers(
    bids: list[BidSnapshot],
    offers: list[NormalizedOffer],
    reports: list[OfferMatchReport],
    comparison: PriceComparison,
    preferences: RankingPreferences | None = None,
) -> RankingResult:
    prefs = preferences or RankingPreferences()
    requirement_boost, price_boost, applied, ignored = _parse_priorities(prefs.priority)

    weights = dict(DEFAULT_WEIGHTS)
    weights["price"] *= price_boost
    warnings = [f"Unrecognized priority '{p}' was ignored." for p in ignored]
    warnings.extend(comparison.warnings)
    if not bids:
        return RankingResult(weights_used=weights, warnings=[*warnings, "No bids to rank."])

    offers_by_id = {o.bid_id: o for o in offers}
    reports_by_id = {r.bid_id: r for r in reports}
    prices_by_id = {p.bid_id: p for p in comparison.breakdowns}
    comparable_totals = [
        p.total_price for p in comparison.breakdowns if p.comparable and p.total_price
    ]
    lowest = min(comparable_totals) if comparable_totals else None

    drafts: list[RankedOffer] = []
    for bid in bids:
        item = prices_by_id[bid.id]
        offer = offers_by_id.get(bid.id)
        report = reports_by_id.get(bid.id)

        fit, fit_cov = _fit(report, requirement_boost)
        values = {
            "fit": fit,
            "price": _price_score(item, lowest, prefs.budget_strict),
            "vendor": _vendor_score(bid),
        }
        coverage = {
            "fit": fit_cov,
            "price": _price_coverage(item),
            "vendor": 1.0 if values["vendor"] is not None else 0.0,
        }
        applicable = [c for c in weights if not (c == "fit" and fit_cov is None)]
        confidence = sum(weights[c] * (coverage[c] or 0.0) for c in applicable) / sum(
            weights[c] for c in applicable
        )

        known = [c for c in applicable if values[c] is not None]
        weight_known = sum(weights[c] for c in known)
        score = sum(weights[c] * values[c] for c in known) / weight_known if known else None
        rank_value = score * confidence + NEUTRAL * (1 - confidence) if score is not None else None

        reasons: list[str] = []
        if prefs.budget_strict and item.over_budget:
            reasons.append("over_budget")
        if not item.comparable:
            reasons.append("price_not_comparable")
        if offer is not None and offer.status != ExtractionStatus.OK:
            reasons.append("offer_details_unavailable")

        strengths, trade_offs, questions = _narrative(
            bid, report, item, offer, len(comparable_totals)
        )
        drafts.append(
            RankedOffer(
                bid_id=bid.id,
                vendor_name=bid.vendor.company_name,
                rank=0,
                score=None if score is None else round(score, 1),
                rank_value=None if rank_value is None else round(rank_value, 1),
                confidence=round(confidence, 2),
                components={c: None if v is None else round(v, 1) for c, v in values.items()},
                eligible=not reasons,
                ineligible_reasons=reasons,
                strengths=strengths,
                trade_offs=trade_offs,
                questions_for_vendor=questions,
            )
        )

    def order(o: RankedOffer):
        total = prices_by_id[o.bid_id].total_price
        return (
            not o.eligible,
            -(o.rank_value if o.rank_value is not None else -1.0),
            -o.confidence,
            total if total is not None else Decimal("Infinity"),
            o.bid_id,
        )

    ranked = sorted(drafts, key=order)
    for position, offer_rank in enumerate(ranked, start=1):
        offer_rank.rank = position

    eligible = [o for o in ranked if o.eligible]
    recommended = None
    close_call = False
    if not eligible:
        warnings.append("No eligible bid can be recommended.")
    elif eligible[0].confidence < MIN_CONFIDENCE_TO_RECOMMEND or eligible[0].rank_value is None:
        warnings.append(
            "Not enough verified information to recommend a bid; review the open questions."
        )
    else:
        recommended = eligible[0].bid_id
        if len(eligible) > 1 and eligible[1].rank_value is not None:
            close_call = eligible[0].rank_value - eligible[1].rank_value < CLOSE_CALL_POINTS

    return RankingResult(
        ranked=ranked,
        recommended_bid_id=recommended,
        close_call=close_call,
        weights_used=weights,
        priorities_applied=applied,
        warnings=warnings,
    )
