"""Authenticated endpoint for comparing bids on a caller-owned enquiry."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.capabilities.bid_analyzer.api_schemas import BidAnalyzeRequest, BidAnalyzeResponse
from app.capabilities.bid_analyzer.data_source import EnquiryAccessError
from app.capabilities.bid_analyzer.orchestrator import analyze
from app.core.route_auth import require_user_capability
from app.swabi.read_transport import SwabiReadError

router = APIRouter(prefix="/api/v1/bids", tags=["bid analyzer"])

user_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="UserBearerAuth",
    description="User JWT forwarded to the Swabi backend for live-data requests.",
)


@router.post(
    "/analyze",
    response_model=BidAnalyzeResponse,
    dependencies=[require_user_capability("ai:bids:analyze", legacy_service_token=False)],
)
async def analyze_bids(
    payload: BidAnalyzeRequest,
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(user_bearer),
    ],
) -> BidAnalyzeResponse:
    if credentials is None or not credentials.credentials.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        response = await asyncio.to_thread(
            analyze,
            credentials.credentials.strip(),
            payload,
        )
    except EnquiryAccessError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Enquiry not found for this user",
        ) from exc
    except SwabiReadError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Swabi data could not be read",
        ) from exc

    response.request_id = getattr(request.state, "request_id", "")
    return response
