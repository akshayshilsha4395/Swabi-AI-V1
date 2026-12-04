from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.capabilities.bid_analyzer.explanation import generate_explanation
from app.capabilities.bid_analyzer.prompts import EXPLANATION_SYSTEM_PROMPT
from app.core.exceptions import AIProviderError, AITimeoutError, AIValidationError


@pytest.mark.parametrize(
    "error",
    [
        AIProviderError("provider unavailable"),
        AITimeoutError("provider timed out"),
        AIValidationError("invalid structured result"),
    ],
)
def test_ai_errors_fall_back_to_no_explanation(error):
    gateway = Mock()
    gateway.generate_structured_sync.side_effect = error

    assert generate_explanation({"offers": [{"bid_id": "bid-1"}]}, gateway=gateway) is None
    gateway.generate_structured_sync.assert_called_once()


def test_explanation_uses_compact_facts_and_checks_one_reason_per_bid():
    gateway = Mock()
    gateway.generate_structured_sync.return_value = SimpleNamespace(
        summary="Bid 1 ranks first.",
        recommendation=None,
        bid_reasons=[SimpleNamespace(bid_id="bid-1", reason="It has the top supplied score.")],
    )
    facts = {"offers": [{"bid_id": "bid-1", "score": 83.2}]}

    output = generate_explanation(facts, gateway=gateway)

    assert output.summary == "Bid 1 ranks first."
    assert gateway.generate_structured_sync.call_args.kwargs["prompt"] == (
        '{"offers":[{"bid_id":"bid-1","score":83.2}]}'
    )
    assert "Use only facts supplied in the JSON" in EXPLANATION_SYSTEM_PROMPT
    assert "Never invent or recalculate prices" in EXPLANATION_SYSTEM_PROMPT


def test_decimal_prices_serialize_as_json_strings():
    gateway = Mock()
    gateway.generate_structured_sync.return_value = SimpleNamespace(
        summary="The bids have different prices.",
        recommendation=None,
        bid_reasons=[SimpleNamespace(bid_id="bid-1", reason="The supplied price is INR 1000.")],
    )

    generate_explanation(
        {"offers": [{"bid_id": "bid-1", "total_price": Decimal("1000.00")}]},
        gateway=gateway,
    )

    assert gateway.generate_structured_sync.call_args.kwargs["prompt"] == (
        '{"offers":[{"bid_id":"bid-1","total_price":"1000.00"}]}'
    )


def test_explanation_with_missing_bid_reason_falls_back_to_none():
    gateway = Mock()
    gateway.generate_structured_sync.return_value = SimpleNamespace(
        summary="Comparison summary.",
        recommendation=None,
        bid_reasons=[],
    )

    assert generate_explanation({"offers": [{"bid_id": "bid-1"}]}, gateway=gateway) is None


def test_invalid_ranking_facts_are_rejected_before_provider_call():
    gateway = Mock()

    with pytest.raises(ValueError, match="offers list"):
        generate_explanation({}, gateway=gateway)

    gateway.generate_structured_sync.assert_not_called()
