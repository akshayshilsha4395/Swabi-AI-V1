from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from uuid import UUID

from fastapi.testclient import TestClient

from app.capabilities.bid_analyzer.api_schemas import (
    BidAnalyzeExplanation,
    BidAnalyzeResponse,
    EnquirySummary,
    ExplanationStatus,
)
from app.capabilities.bid_analyzer.data_source import EnquiryAccessError
from app.capabilities.bid_analyzer.price_schemas import PriceComparison
from app.capabilities.bid_analyzer.schemas import AnalysisInput, EnquirySnapshot
from app.core.config import settings
from app.main import app
from app.swabi.read_transport import SwabiReadError

client = TestClient(app)
ENQUIRY_ID = "40a5a05c-3da2-45ae-8ea4-b5cb13a74cb6"


def _empty_response() -> BidAnalyzeResponse:
    return BidAnalyzeResponse(
        enquiry_id=ENQUIRY_ID,
        enquiry_summary=EnquirySummary(id=ENQUIRY_ID, requirements={}),
        total_bids=0,
        analyzed_bids=0,
        price_comparison=PriceComparison(currency="INR"),
        explanation=BidAnalyzeExplanation(status=ExplanationStatus.SKIPPED),
        prompt_version="bid_explain_test",
    )


def _assertion(scopes: list[str]) -> tuple[str, str]:
    principal = {
        "sub": "user-123",
        "audience": "customer",
        "scopes": scopes,
        "exp": int(time.time()) + 60,
    }
    encoded = base64.urlsafe_b64encode(json.dumps(principal).encode()).decode().rstrip("=")
    signature = hmac.new(
        settings.ai_gateway_auth_secret.encode(),
        encoded.encode(),
        hashlib.sha256,
    ).hexdigest()
    return encoded, signature


def test_missing_auth_returns_401(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "legacy_service_token")

    response = client.post("/api/v1/bids/analyze", json={"enquiry_id": ENQUIRY_ID})

    assert response.status_code == 401


def test_wrong_gateway_scope_returns_403(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "gateway")
    monkeypatch.setattr(settings, "ai_gateway_auth_secret", "test-bid-gateway-secret")
    context, signature = _assertion(["ai:support:ask"])

    response = client.post(
        "/api/v1/bids/analyze",
        headers={
            "Authorization": "Bearer user-jwt",
            "X-Swabi-Principal": context,
            "X-Swabi-Principal-Signature": signature,
        },
        json={"enquiry_id": ENQUIRY_ID},
    )

    assert response.status_code == 403


def test_another_users_enquiry_returns_404(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "legacy_service_token")
    monkeypatch.setattr(
        "app.api.routes.bid_analyzer.analyze",
        lambda _user_jwt, _payload: (_ for _ in ()).throw(EnquiryAccessError("not owned")),
    )

    response = client.post(
        "/api/v1/bids/analyze",
        headers={"Authorization": "Bearer user-jwt"},
        json={"enquiry_id": ENQUIRY_ID},
    )

    assert response.status_code == 404


def test_swabi_read_error_returns_502(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "legacy_service_token")
    monkeypatch.setattr(
        "app.api.routes.bid_analyzer.analyze",
        lambda _user_jwt, _payload: (_ for _ in ()).throw(SwabiReadError("read failed")),
    )

    response = client.post(
        "/api/v1/bids/analyze",
        headers={"Authorization": "Bearer user-jwt"},
        json={"enquiry_id": ENQUIRY_ID},
    )

    assert response.status_code == 502


def test_enquiry_with_no_eligible_bids_returns_without_llm(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "legacy_service_token")
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.fetch_analysis_input",
        lambda user_jwt, enquiry_id: AnalysisInput(
            enquiry=EnquirySnapshot(id=enquiry_id),
            bids=[],
        ),
    )
    monkeypatch.setattr(
        "app.capabilities.bid_analyzer.orchestrator.generate_explanation",
        lambda _facts: (_ for _ in ()).throw(AssertionError("explanation must not run")),
    )

    response = client.post(
        "/api/v1/bids/analyze",
        headers={"Authorization": "Bearer user-jwt"},
        json={"enquiry_id": ENQUIRY_ID},
    )

    assert response.status_code == 200
    assert response.json()["ranked_bids"] == []
    assert response.json()["explanation"]["status"] == "skipped"


def test_normal_response_forwards_user_jwt_and_sets_request_id(monkeypatch):
    monkeypatch.setattr(settings, "ai_auth_mode", "legacy_service_token")
    captured: dict[str, object] = {}

    def fake_analyze(user_jwt, payload):
        captured["user_jwt"] = user_jwt
        captured["payload"] = payload
        return _empty_response()

    monkeypatch.setattr("app.api.routes.bid_analyzer.analyze", fake_analyze)

    response = client.post(
        "/api/v1/bids/analyze",
        headers={
            "Authorization": "Bearer user-jwt",
            "X-Request-ID": "bid-request-123",
        },
        json={"enquiry_id": ENQUIRY_ID, "preferences": {"priority": ["budget"]}},
    )

    assert response.status_code == 200
    assert captured["user_jwt"] == "user-jwt"
    assert captured["payload"].enquiry_id == UUID(ENQUIRY_ID)
    assert response.json()["request_id"] == "bid-request-123"
