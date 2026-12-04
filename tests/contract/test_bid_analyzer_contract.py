"""Public response field-set lock for bid analysis."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.capabilities.bid_analyzer.api_schemas import (
    BidAnalyzeExplanation,
    BidAnalyzeResponse,
    EnquirySummary,
    ExplanationStatus,
)
from app.capabilities.bid_analyzer.price_schemas import PriceComparison
from app.core.config import settings
from app.main import app

client = TestClient(app)
ENQUIRY_ID = "40a5a05c-3da2-45ae-8ea4-b5cb13a74cb6"


def test_bid_analyze_response_fields_are_locked(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "legacy_service_token")
    response_model = BidAnalyzeResponse(
        enquiry_id=ENQUIRY_ID,
        enquiry_summary=EnquirySummary(id=ENQUIRY_ID, requirements={}),
        total_bids=0,
        analyzed_bids=0,
        price_comparison=PriceComparison(currency="INR"),
        explanation=BidAnalyzeExplanation(status=ExplanationStatus.SKIPPED),
        prompt_version="bid_explain_test",
    )
    monkeypatch.setattr("app.api.routes.bid_analyzer.analyze", lambda jwt, request: response_model)

    response = client.post(
        "/api/v1/bids/analyze",
        headers={"Authorization": "Bearer user-jwt"},
        json={"enquiry_id": ENQUIRY_ID},
    )

    assert response.status_code == 200
    assert set(response.json()) == {
        "enquiry_id",
        "analysis_version",
        "total_bids",
        "analyzed_bids",
        "enquiry_summary",
        "extracted_offers",
        "ranked_bids",
        "recommended_bid_id",
        "close_call",
        "price_comparison",
        "requirement_comparison",
        "explanation",
        "warnings",
        "assumptions",
        "metadata",
        "prompt_version",
        "request_id",
        "success",
    }
