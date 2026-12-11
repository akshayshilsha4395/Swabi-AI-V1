"""Tests for the enquiry service with a mocked LLM gateway."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.capabilities.enquiry import service as svc
from app.capabilities.enquiry.constants import (
    FIELD_ACCOMMODATION,
    FIELD_DESTINATION,
    TourGuide,
)
from app.capabilities.enquiry.prompts import (
    ENQUIRY_PROMPT_VERSION,
    ENQUIRY_SYSTEM_PROMPT,
)
from app.capabilities.enquiry.schemas import (
    Child,
    DateFlexibility,
    EnquiryBudget,
    EnquiryExtraction,
    EnquiryExtractRequest,
    EnquiryRequirements,
    TravelerDetail,
)
from app.llm.gateway import _build_structured_prompt
from app.llm.groq import GroqProvider, _estimate_request_tokens

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _full_extraction() -> EnquiryExtraction:
    return EnquiryExtraction(
        title="5-day family trip to Manali",
        description="5-day family trip",
        destination="Manali",
        travel_date="15/12/26",
        travel_date_end="19/12/26",
        duration_days=5,
        travelers=4,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
            TravelerDetail(name="Aarav", type="adult"),
            TravelerDetail(name="Meera", type="adult"),
        ],
        budget=EnquiryBudget(amount=60000, currency="INR"),
        requirements=EnquiryRequirements(
            accommodation="5-Star Hotel",
            meals=["All Meals"],
            transport="Private SUV",
            activities=["Skiing"],
            tour_guide="English Speaking Guide",
            special_requests="Senior citizen friendly",
        ),
    )


@pytest.fixture
def mock_gateway():
    gateway = MagicMock()
    gateway.generate_structured_sync.return_value = _full_extraction()
    return gateway


@pytest.fixture
def patch_gateway(mock_gateway):
    """Patch the service-level gateway getter for the duration of a test."""
    with patch(
        "app.capabilities.enquiry.service._get_gateway",
        return_value=mock_gateway,
    ) as p:
        yield p


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


# def test_understand_returns_response(patch_gateway, mock_gateway):
#     r = svc.understand("5-day family trip to Manali from 15/12/26 to 19/12/26")
#     assert r.extraction.destination == "Manali"
#     assert r.extraction.duration_days == 5
#     assert r.completeness == 1.0
#     assert r.missing_fields == []


def test_understand_passes_system_prompt(patch_gateway, mock_gateway):
    svc.understand("test message")
    kwargs = mock_gateway.generate_structured_sync.call_args.kwargs
    assert "system" in kwargs
    assert "structured-data extractor" in kwargs["system"]
    assert (
        "every human-readable string in the JSON response MUST be idiomatic English"
        in kwargs["system"]
    )
    assert "{reference_date}" not in kwargs["system"]


def test_understand_passes_temperature_zero(patch_gateway, mock_gateway):
    svc.understand("test message")
    kwargs = mock_gateway.generate_structured_sync.call_args.kwargs
    assert kwargs.get("temperature") == 0.0


def test_understand_sets_prompt_version(patch_gateway):
    r = svc.understand("test message")
    assert r.prompt_version == ENQUIRY_PROMPT_VERSION
    assert r.prompt_version.startswith("enquiry_")


def test_understand_sets_provider(patch_gateway):
    r = svc.understand("test message")
    assert r.provider == "groq"


def test_maximum_enquiry_message_fits_active_groq_budget():
    system = ENQUIRY_SYSTEM_PROMPT.replace("{reference_date}", "17/11/2026")
    max_message_length = EnquiryExtractRequest.model_json_schema()["properties"]["message"][
        "maxLength"
    ]
    prompt = _build_structured_prompt("x" * max_message_length, EnquiryExtraction)
    payload = GroqProvider()._build_payload(
        prompt,
        system,
        temperature=0.0,
        json_mode=True,
        extra={},
    )

    assert _estimate_request_tokens(payload) <= 9000


# ---------------------------------------------------------------------------
# Date assumptions
# ---------------------------------------------------------------------------


def test_broad_date_period_clears_unsupported_exact_dates(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.travel_date = "24/12/26"
    extraction.travel_date_end = "29/12/26"
    extraction.date_flexibility = DateFlexibility(
        is_flexible=False,
        window_days=7,
        note="24/12/26",
    )
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("6-day honeymoon trip in the last week of December")

    assert r.extraction.travel_date is None
    assert r.extraction.travel_date_end is None
    assert r.extraction.date_flexibility is not None
    assert r.extraction.date_flexibility.is_flexible is True
    assert r.extraction.date_flexibility.window_days is None
    assert r.extraction.date_flexibility.note == "last week of December"


def test_unsupported_date_flexibility_note_is_not_trusted(patch_gateway, mock_gateway):
    extraction = EnquiryExtraction(
        date_flexibility=DateFlexibility(
            is_flexible=True,
            note="late December",
        )
    )
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("I would like to plan a trip")

    assert r.extraction.date_flexibility is not None
    assert r.extraction.date_flexibility.note is None
    assert "travel_date" in r.missing_fields
    assert "travel_date_end" in r.missing_fields


def test_honeymoon_example_reports_required_answers_not_given(
    patch_gateway,
    mock_gateway,
):
    extraction = EnquiryExtraction(
        destination="Kerala",
        travel_date="24/12/26",
        travel_date_end="29/12/26",
        duration_days=6,
        travelers=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
        ],
        budget=EnquiryBudget(amount=85000, currency="INR", is_per_person=False),
        requirements=EnquiryRequirements(
            accommodation="Luxury Resort",
            meals=["Breakfast", "Dinner"],
            transport="Private Cab (Sedan)",
            activities=[
                "Houseboat Stay",
                "Local Sightseeing",
                "Photography",
            ],
            special_requests=(
                "candlelight dinner, scenic views, peaceful locations, not too crowded"
            ),
        ),
        property_type="resort",
        tags=["romantic", "honeymoon", "luxury", "peaceful"],
    )
    mock_gateway.generate_structured_sync.return_value = extraction

    message = (
        "We are planning a romantic 6-day honeymoon trip to Kerala in the last week "
        "of December. We are 2 adults and our budget is approximately 85,000 INR for "
        "both of us. We prefer luxury 4-star or 5-star resorts with breakfast and "
        "dinner included. We want to explore Munnar, Alleppey backwaters and enjoy "
        "a private houseboat stay for one night. Please arrange private cab "
        "transportation from Kochi airport. We would also love candlelight dinner, "
        "scenic views and some photography spots. Prefer peaceful locations, not "
        "too crowded."
    )
    r = svc.understand(message)

    assert r.extraction.travel_date is None
    assert r.extraction.travel_date_end is None
    assert r.extraction.date_flexibility is not None
    assert r.extraction.trip_type == "others"
    assert r.extraction.requirements.accommodation is None
    assert r.extraction.property_type == "resort+houseboat"
    assert r.extraction.duration_nights == 5
    assert r.extraction.requirements.transport == "Private Cab"
    assert r.extraction.requirements.activities == ["Houseboat Stay", "Local Sightseeing"]
    special_requests = r.extraction.requirements.special_requests
    assert special_requests is not None
    assert "peaceful locations" in special_requests
    assert "not too crowded" in special_requests
    assert "private houseboat stay for one night" in special_requests.casefold()
    assert "requested activity: candlelight dinner" in special_requests.casefold()
    assert "requested activity: scenic views" in special_requests.casefold()
    assert {"4-star", "5-star"}.issubset(r.extraction.tags)
    assert r.missing_fields == [
        "travel_date",
        "travel_date_end",
        "accommodation",
        "tour_guide",
    ]
    assert [question.field for question in r.clarifying_questions] == r.missing_fields
    assert r.completeness == 0.6
    expected_extraction = r.extraction.model_dump()
    repeated = svc.understand(message)
    assert repeated.extraction.model_dump() == expected_extraction


def test_family_example_preserves_dates_destinations_transport_and_room_type(
    patch_gateway,
    mock_gateway,
):
    extraction = EnquiryExtraction(
        title="7-day family vacation to Himachal Pradesh",
        description=(
            "7-day family vacation to Himachal Pradesh for a family of 6, "
            "visiting Shimla, Manali and Solang Valley"
        ),
        destination="Himachal Pradesh",
        date_flexibility=DateFlexibility(is_flexible=True, note="June"),
        duration_days=7,
        duration_nights=6,
        travelers=6,
        adults=4,
        children=[{"age": 5}, {"age": 10}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
            TravelerDetail(name="Aarav", type="adult"),
            TravelerDetail(name="Meera", type="adult"),
            TravelerDetail(name="Kabir", type="child"),
            TravelerDetail(name="Tara", type="child"),
        ],
        budget=EnquiryBudget(amount=120000, currency="INR", is_per_person=False),
        requirements=EnquiryRequirements(
            accommodation="4-star Resort",
            meals=["Breakfast"],
            transport="Tempo Traveller (12-Seater)",
            activities=[
                "Paragliding",
                "River Rafting",
                "Snow Activities",
                "Local Sightseeing",
            ],
            special_requests=(
                "Ensure comfortable travel for senior citizen and avoid excessive "
                "walking; Two family rooms with mountain views; Pickup from Chandigarh"
            ),
        ),
        rooms=2,
        property_type="resort",
        trip_type="family",
        tags=["family", "7-day", "4-star", "mountain"],
    )
    mock_gateway.generate_structured_sync.return_value = extraction
    message = (
        "We are planning a 7-day family vacation to Himachal Pradesh sometime in "
        "the second week of June. We are 4 adults and 2 children aged 5 and 10. "
        "Our total budget is around 1.2 lakh INR. We prefer 4-star hotels or "
        "comfortable mountain resorts with breakfast included. We would like to "
        "visit Shimla, Manali and Solang Valley. Activities should include "
        "paragliding, river rafting, snow activities if available, and local "
        "sightseeing. We need a private tempo traveller from Chandigarh for the "
        "entire trip. We prefer two family rooms with mountain views. One "
        "traveller is a senior citizen, so please ensure comfortable travel and "
        "avoid excessive walking. We are flexible with travel dates by 2-3 days."
    )

    r = svc.understand(message)
    date_flexibility = r.extraction.date_flexibility
    assert date_flexibility is not None
    assert date_flexibility.note is not None
    assert date_flexibility.window_days == 3
    assert "second week of June" in date_flexibility.note
    assert "2-3 days" in date_flexibility.note
    assert r.extraction.travel_date is None
    assert r.extraction.description is not None
    assert "Shimla, Manali and Solang Valley" in r.extraction.description
    assert "3 adults and 2 children (ages 5, 10)" in r.extraction.description
    assert r.extraction.seniors == 1
    assert r.extraction.requirements.accommodation is None
    assert r.extraction.property_type == "hotel+resort"
    assert r.extraction.requirements.transport == "Private Tempo Traveller"
    assert r.extraction.rooms == 2
    assert (
        "two family rooms with mountain views"
        in (r.extraction.requirements.special_requests or "").casefold()
    )
    assert "Pickup from Chandigarh" in (r.extraction.requirements.special_requests or "")
    assert r.missing_fields == [
        "travel_date", "travel_date_end", "accommodation", "tour_guide", "traveler_names",
    ]
    assert [question.field for question in r.clarifying_questions] == r.missing_fields
    assert r.completeness == 0.5


def test_duration_does_not_create_date_end(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.travel_date_end = "17/12/26"
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("Trip to Goa on 15/12/26 for 3-5 nights")

    assert r.extraction.travel_date == "15/12/26"
    assert r.extraction.travel_date_end is None


def test_unambiguous_relative_date_is_not_discarded(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.travel_date = "30/11/26"
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("Trip to Goa in two weeks")

    assert r.extraction.travel_date == "30/11/26"


def test_explicit_date_range_is_preserved(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.travel_date_end = "20/12/26"
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("Goa from 15/12/26 to 20/12/26")

    assert r.extraction.travel_date == "15/12/26"
    assert r.extraction.travel_date_end == "20/12/26"


def test_non_english_month_names_preserve_model_extracted_date_range(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Rajasthan",
        travel_date="15/01/27",
        travel_date_end="21/01/27",
        travelers=3,
    )

    result = svc.understand("हम 15 जनवरी से 21 जनवरी 2027 तक राजस्थान की यात्रा की योजना बना रहे हैं।")

    assert result.extraction.travel_date == "15/01/27"
    assert result.extraction.travel_date_end == "21/01/27"


def test_date_range_with_shared_month_is_preserved(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.travel_date = "24/12/26"
    extraction.travel_date_end = "29/12/26"
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("Kerala from 24 to 29 December")

    assert r.extraction.travel_date == "24/12/26"
    assert r.extraction.travel_date_end == "29/12/26"


# ---------------------------------------------------------------------------
# Missing fields
# ---------------------------------------------------------------------------


def test_partial_extraction_reports_missing(patch_gateway, mock_gateway):
    partial = EnquiryExtraction(
        destination="Goa",
        duration_days=3,
        travelers=2,
        description="Short trip",
        budget=EnquiryBudget(amount=20000),
        requirements=EnquiryRequirements(accommodation="Villa"),
    )
    mock_gateway.generate_structured_sync.return_value = partial

    r = svc.understand("test")
    assert FIELD_DESTINATION not in r.missing_fields
    assert FIELD_ACCOMMODATION not in r.missing_fields
    assert "meals" in r.missing_fields
    assert "activities" in r.missing_fields
    assert "tour_guide" in r.missing_fields
    assert "special_requests" in r.missing_fields
    assert "transport" in r.missing_fields


def test_completeness_score_partial(patch_gateway, mock_gateway):
    partial = EnquiryExtraction(destination="Goa")
    mock_gateway.generate_structured_sync.return_value = partial
    r = svc.understand("test")
    assert 0.0 < r.completeness < 1.0


def test_missing_budget_is_asked_without_affecting_completeness(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Manali",
        travelers=2,
    )

    result = svc.understand("I want to plan a trip to Manali for 2 people.")

    assert result.completeness == 0.1
    assert {question.field for question in result.clarifying_questions} == {
        "travel_date", "travel_date_end", "accommodation", "transport",
        "meals", "tour_guide", "activities", "special_requests", "traveler_names",
        "budget",
    }


# ---------------------------------------------------------------------------
# Currency hint
# ---------------------------------------------------------------------------


def test_currency_hint_fills_missing_currency(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.budget = EnquiryBudget(amount=60000, currency=None)
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("test", currency_hint="inr")
    assert r.extraction.budget.currency == "INR"


def test_currency_hint_does_not_overwrite_present_currency(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.budget = EnquiryBudget(amount=60000, currency="GBP")
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("test", currency_hint="INR")
    assert r.extraction.budget.currency == "GBP"


def test_currency_hint_ignored_when_budget_is_none(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.budget = None
    mock_gateway.generate_structured_sync.return_value = extraction

    r = svc.understand("test", currency_hint="INR")
    assert r.extraction.budget is None


# ---------------------------------------------------------------------------
# Clarifying questions
# ---------------------------------------------------------------------------


def test_questions_returned_for_missing_required(patch_gateway, mock_gateway):
    partial = EnquiryExtraction()
    mock_gateway.generate_structured_sync.return_value = partial
    r = svc.understand("test")
    assert len(r.clarifying_questions) > 0
    fields = {q.field for q in r.clarifying_questions}
    assert "destination" in fields


def test_questions_capped_at_max(patch_gateway, mock_gateway):
    from app.capabilities.enquiry.constants import MAX_CLARIFYING_QUESTIONS

    partial = EnquiryExtraction()
    mock_gateway.generate_structured_sync.return_value = partial
    r = svc.understand("test")
    assert len(r.clarifying_questions) <= MAX_CLARIFYING_QUESTIONS


# ---------------------------------------------------------------------------
# Gateway errors propagate
# ---------------------------------------------------------------------------


def test_gateway_errors_propagate(patch_gateway, mock_gateway):
    from app.core.exceptions import AIProviderError

    mock_gateway.generate_structured_sync.side_effect = AIProviderError("boom")
    with pytest.raises(AIProviderError):
        svc.understand("test")


def test_title_is_deterministic_and_descriptive(patch_gateway, mock_gateway):
    extraction = _full_extraction()
    extraction.title = "Hello, here is your trip!"
    extraction.trip_type = "honeymoon"
    extraction.destination = "Kerala"
    extraction.duration_days = 6
    mock_gateway.generate_structured_sync.return_value = extraction

    result = svc.understand("6-day honeymoon trip to Kerala")

    assert result.extraction.title == "6-Day honeymoon trip to Kerala"


def test_title_falls_back_to_destination(patch_gateway, mock_gateway):
    extraction = EnquiryExtraction(destination="Goa")
    mock_gateway.generate_structured_sync.return_value = extraction

    result = svc.understand("Trip to Goa")

    assert result.extraction.title == "Trip to Goa"


def test_hotel_and_resort_ratings_are_preserved_separately(
    patch_gateway,
    mock_gateway,
):
    extraction = EnquiryExtraction()
    mock_gateway.generate_structured_sync.return_value = extraction

    result = svc.understand("I want a 4-star hotel or a 5-star resort in Goa")

    assert result.extraction.requirements.accommodation is None
    assert FIELD_ACCOMMODATION in result.missing_fields


@pytest.mark.parametrize("model_accommodation", [None, "Luxury Resort"])
def test_unrated_luxury_hotels_and_resorts_use_luxury_resort_choice(
    patch_gateway,
    mock_gateway,
    model_accommodation,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(accommodation=model_accommodation)
    )

    result = svc.understand("We want luxury hotels and resorts in Kerala.")

    assert result.extraction.requirements.accommodation == "Luxury Resort"
    assert result.extraction.property_type == "hotel+resort"
    assert FIELD_ACCOMMODATION not in result.missing_fields


def test_luxury_beach_resort_remains_primary_with_villa_special_request(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        "We want a luxury beach resort. Special request for interconnected rooms "
        "or a private villa with a swimming pool."
    )

    assert result.extraction.requirements.accommodation == "Luxury Resort"
    assert result.extraction.property_type == "resort"
    special_requests = result.extraction.requirements.special_requests or ""
    assert "Interconnected rooms" in special_requests
    assert "Private villa with a swimming pool" in special_requests


@pytest.mark.parametrize(
    ("message", "model_accommodation"),
    [
        ("We want comfortable luxury hotels", "Hotel"),
        ("Please arrange premium hotels", None),
    ],
)
def test_unrated_luxury_hotel_maps_to_five_star_option(
    patch_gateway,
    mock_gateway,
    message,
    model_accommodation,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(
            accommodation=model_accommodation,
            special_requests="Premium accommodation",
        ),
    )

    result = svc.understand(message)

    assert result.extraction.requirements.accommodation == "5-Star Hotel"
    assert result.extraction.property_type == "hotel"
    assert FIELD_ACCOMMODATION not in result.missing_fields
    assert result.extraction.requirements.special_requests is None


def test_luxury_homestay_keeps_its_existing_accommodation_option(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("We want a luxury homestay.")

    assert result.extraction.requirements.accommodation == "Homestay"
    assert result.extraction.property_type == "homestay"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("We want comfortable hotels and homestays.", "Homestay"),
        ("We want comfortable hotels and villas.", "Villa"),
        ("We want comfortable hotels and houseboats.", "Houseboat"),
    ],
)
def test_unrated_hotel_with_one_supported_stay_type_uses_that_type(
    patch_gateway,
    mock_gateway,
    message,
    expected,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.requirements.accommodation == expected
    assert result.extraction.property_type == "other"
    assert FIELD_ACCOMMODATION not in result.missing_fields


def test_explicit_hotel_rating_takes_precedence_over_luxury_label(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(accommodation="Hotel"),
    )

    result = svc.understand("We want a luxury 5-star hotel")

    assert result.extraction.requirements.accommodation == "5-Star Hotel"


def test_private_cab_does_not_make_houseboat_private(
    patch_gateway,
    mock_gateway,
):
    extraction = EnquiryExtraction(
        requirements=EnquiryRequirements(
            transport="Private Cab",
            accommodation="Houseboat",
        )
    )
    mock_gateway.generate_structured_sync.return_value = extraction

    result = svc.understand("Arrange a private cab to Kochi and a houseboat stay for one night")

    special = result.extraction.requirements.special_requests or ""
    assert "houseboat stay for one night" in special.casefold()
    assert "private houseboat" not in special.casefold()


def test_explicit_private_one_night_houseboat_is_preserved(
    patch_gateway,
    mock_gateway,
):
    extraction = EnquiryExtraction()
    mock_gateway.generate_structured_sync.return_value = extraction

    result = svc.understand("I want a private houseboat stay for one night in Alleppey")

    special = result.extraction.requirements.special_requests or ""
    assert "private houseboat stay for one night" in special.casefold()


def test_budget_range_is_recovered_when_llm_omits_it(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        duration_days=3,
        travelers=2,
    )

    result = svc.understand(
        "Trip to Goa for 2 people. Our budget is between 40k and 60k INR total."
    )

    assert result.extraction.budget_range_min == 40000
    assert result.extraction.budget_range_max == 60000
    assert "budget" not in result.missing_fields


def test_budget_per_person_is_preserved_by_fallback(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        duration_days=3,
        travelers=2,
    )

    result = svc.understand("Trip to Goa for 2 people. Budget is 25k INR per person.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.amount == 25000
    assert result.extraction.budget.currency == "INR"
    assert result.extraction.budget.is_per_person is True


def test_solo_traveler_budget_defaults_to_per_person(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=1,
        budget=EnquiryBudget(amount=25000, currency="INR"),
    )

    result = svc.understand("I am travelling solo. My budget is 25k INR.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is True


def test_solo_total_budget_is_per_person(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=1,
        budget=EnquiryBudget(amount=34000, currency="INR", is_per_person=False),
    )

    result = svc.understand("I am travelling solo. My total budget is 34k INR.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is True


def test_named_first_person_solo_ignores_plural_preference_wording(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        traveler_details=[TravelerDetail(name="Aman", type="adult")],
        budget=EnquiryBudget(amount=34000, currency="INR", is_per_person=False),
    )

    result = svc.understand(
        "I (Aman 32) am planning a backpacking trip to Shimla. "
        "We want clean budget hostels and homestays. "
        "Budget is ₹34,000 INR total."
    )

    assert result.extraction.travelers == 1
    assert result.extraction.adults == 1
    assert result.extraction.trip_type == "myself"
    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is True


def test_named_person_and_unnumbered_friends_does_not_assume_solo(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        description="Harsh and friends; from 05/02/27 to 10/02/27; 1 travellers",
        travelers=1,
        adults=1,
        seniors=0,
        traveler_details=[TravelerDetail(name="Harsh", type="adult")],
        trip_type="myself",
        budget=EnquiryBudget(amount=45000, currency="INR", is_per_person=True),
    )

    result = svc.understand(
        "Me(Harsh) and my friends are planning a trip to Manali from 5 February "
        "to 10 February 2027. Budget is ₹45,000 total."
    )

    assert result.extraction.travelers is None
    assert result.extraction.adults is None
    assert result.extraction.seniors is None
    assert [detail.name for detail in result.extraction.traveler_details] == ["Harsh"]
    assert result.extraction.trip_type == "others"
    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is False
    assert result.extraction.budget.per_person_amount is None
    assert "traveler_names" in result.missing_fields
    traveler_question = next(
        question
        for question in result.clarifying_questions
        if question.field == "traveler_names"
    )
    assert "total number of travellers" in traveler_question.question
    assert "1 travellers" not in (result.extraction.description or "").casefold()


def test_first_person_trip_without_companions_defaults_to_one_traveler(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        budget=EnquiryBudget(amount=25000, currency="INR"),
    )

    result = svc.understand(
        "I want to travel Almora from 12 March to 14 March 2027. "
        "I prefer a single room, pet friendly accommodation, and a budget of 25,000 INR."
    )

    assert result.extraction.travelers == 1
    assert result.extraction.trip_type == "myself"
    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is True
    name_question = next(
        question for question in result.clarifying_questions if question.field == "traveler_names"
    )
    assert "name, age, and gender" in name_question.question


def test_solo_budget_scope_is_applied_after_follow_up_merge(patch_gateway, mock_gateway):
    previous = EnquiryExtraction(
        travelers=1,
        budget=EnquiryBudget(amount=25000, currency="INR"),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(travelers=1)

    result = svc.understand("I am travelling solo.", previous_extraction=previous)

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is True


def test_explicit_total_budget_is_not_per_person(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        budget=EnquiryBudget(amount=4000, currency="INR", is_per_person=True),
    )

    result = svc.understand("We are 4 people and our total budget is 4k INR.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is False


def test_total_budget_scope_is_not_hidden_by_budget_trip_descriptor(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        budget=EnquiryBudget(amount=34000, currency="INR"),
    )

    result = svc.understand(
        "I am planning a budget backpacking trip for two. "
        "Budget is ₹34,000 INR total."
    )

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is False


def test_explicit_per_person_budget_applies_to_multiple_travelers(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        budget=EnquiryBudget(amount=4000, currency="INR", is_per_person=False),
    )

    result = svc.understand("We are 4 people and our budget is 4k INR per person.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is True


def test_unspecified_multi_traveler_budget_defaults_to_group_total(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        description="A trip with a total budget of 4k INR.",
        budget=EnquiryBudget(amount=4000, currency="INR", is_per_person=False),
    )

    result = svc.understand("We are 4 people and our budget is 4k INR.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is False


def test_travelers_are_derived_from_explicit_adults_and_children(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Manali",
        adults=2,
        children=[{"age": 7}, {"age": 11}],
        duration_days=5,
    )

    result = svc.understand("Family trip to Manali for 2 adults and 2 children")

    assert result.extraction.travelers == 4


def test_adults_are_counted_from_complete_typed_traveler_names(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        adults=2,
        traveler_details=[
            TravelerDetail(name="Yami", type="adult"),
            TravelerDetail(name="John", type="adult"),
        ],
    )

    result = svc.understand("I (Yami) want to travel with my brother (John).")

    assert result.extraction.adults == 2


def test_traveler_age_bands_override_inconsistent_profile_types(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        adults=4,
        traveler_details=[
            TravelerDetail(name="A", type="adult", age=11),
            TravelerDetail(name="B", type="adult", age=12),
            TravelerDetail(name="C", type="adult", age=59),
            TravelerDetail(name="D", type="adult", age=60),
        ],
    )

    result = svc.understand("We are travelling as a group of four.")

    assert result.extraction.adults == 2
    assert [child.age for child in result.extraction.children] == [11]
    assert result.extraction.seniors == 1


def test_child_age_list_reclassifies_ages_above_child_band(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("Family trip for 3 children aged 11, 12 and 60.")

    assert result.extraction.travelers == 3
    assert result.extraction.adults == 1
    assert [child.age for child in result.extraction.children] == [11]
    assert result.extraction.seniors == 1


@pytest.mark.parametrize(
    ("message", "travelers", "model_trip_type", "expected"),
    [
        ("I want to travel solo.", 1, None, "myself"),
        ("I am travelling with my brother.", 2, None, "family"),
        ("We are planning a honeymoon.", 2, "honeymoon", "others"),
        ("We are travelling with friends.", 3, "friends", "others"),
        ("Plan a trip to Jammu.", None, None, "others"),
    ],
)
def test_trip_type_is_always_normalized_to_supported_category(
    patch_gateway,
    mock_gateway,
    message,
    travelers,
    model_trip_type,
    expected,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=travelers,
        trip_type=model_trip_type,
    )

    result = svc.understand(message)

    assert result.extraction.trip_type == expected


def test_date_range_derives_duration_only_when_missing(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        travel_date="15/12/26",
        travel_date_end="17/12/26",
        travelers=2,
    )

    result = svc.understand("Trip to Goa from 15/12/26 to 17/12/26")

    assert result.extraction.duration_days == 3
    assert result.extraction.duration_nights == 2


def test_reversed_date_range_is_rejected(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        travel_date="20/12/26",
        travel_date_end="15/12/26",
        travelers=2,
    )

    result = svc.understand("Trip to Goa from 15/12/26 to 20/12/26")

    assert result.extraction.travel_date is None
    assert result.extraction.travel_date_end is None


def test_duration_does_not_generate_end_date(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        travel_date="15/12/26",
        duration_days=5,
        travelers=2,
    )

    result = svc.understand("5-day trip to Goa starting 15/12/26")

    assert result.extraction.travel_date == "15/12/26"
    assert result.extraction.travel_date_end is None


def test_transport_phrases_are_preserved_and_do_not_prompt_again(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        duration_days=3,
        travelers=2,
    )

    result = svc.understand("Plan a 3-day trip to Goa for 2 people with local transportation.")

    assert result.extraction.requirements.transport is None
    assert "Local transportation requested" in (
        result.extraction.requirements.special_requests or ""
    )
    assert "transport" in result.missing_fields


def test_public_transportation_is_normalized_to_local_transportation(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("I prefer public transportation.")

    assert result.extraction.requirements.transport is None
    assert "Local transportation requested" in (
        result.extraction.requirements.special_requests or ""
    )
    assert "transport" in result.missing_fields


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("We prefer shared transportation.", "Shared Coach"),
        ("We prefer shared transport.", "Shared Coach"),
        ("Please arrange a shared shuttle.", "Shared Coach"),
        ("We need a shared bus.", "Shared Coach"),
        ("We need a 12-seater Tempo Traveller.", "Tempo Traveller (12-Seater)"),
        ("We need a Tempo Traveler with 12 seats.", "Tempo Traveller (12-Seater)"),
        ("We need a 12 seat tempo traveller.", "Tempo Traveller (12-Seater)"),
        ("We need a Tempo Traveller for the trip.", "Private Tempo Traveller"),
        ("We need an SUV for the trip.", "Private SUV"),
    ],
)
def test_transport_synonyms_map_to_supported_constants(
    patch_gateway,
    mock_gateway,
    message,
    expected,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.requirements.transport == expected
    assert "transport" not in result.missing_fields


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "For transport, we prefer a Tempo Traveller or an SUV.",
            "Private Tempo Traveller",
        ),
        (
            "For transport, we prefer an SUV or a Tempo Traveller.",
            "Private SUV",
        ),
    ],
)
def test_transport_alternatives_use_first_supported_option(
    patch_gateway,
    mock_gateway,
    message,
    expected,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.requirements.transport == expected
    assert "transport" not in result.missing_fields
    assert "Tempo Traveller or SUV" in (
        result.extraction.requirements.special_requests or ""
    )


def test_transport_alternatives_are_not_duplicated_in_special_requests(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(
            special_requests="Transport options: Tempo Traveller or SUV",
        )
    )

    result = svc.understand("For transport, we prefer a Tempo Traveller or an SUV.")

    special_requests = result.extraction.requirements.special_requests or ""
    assert result.extraction.requirements.transport == "Private Tempo Traveller"
    assert special_requests.casefold().count("tempo traveller") == 1
    assert special_requests.casefold().count("suv") == 1


def test_four_wheel_drive_suv_details_survive_transport_normalization(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("We need a private 4x4 SUV.")

    assert result.extraction.requirements.transport == "Private SUV"
    assert "4x4 suv requested" in (
        result.extraction.requirements.special_requests or ""
    ).casefold()


def test_shared_transport_is_not_repeated_in_special_requests(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(
            transport="Shared Transportation",
            special_requests="Shared transportation requested",
        )
    )

    result = svc.understand("We prefer shared transportation.")

    assert result.extraction.requirements.transport == "Shared Coach"
    assert "shared transportation" not in (
        result.extraction.requirements.special_requests or ""
    ).casefold()


def test_single_room_sets_room_count_to_one(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("I prefer a single room.")

    assert result.extraction.rooms == 1


def test_vegetarian_meals_are_preserved_without_inventing_meal_timing(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("I prefer vegetarian meals and have no special requirements.")

    assert result.extraction.requirements.meals == []
    assert result.extraction.requirements.special_requests == (
        "Vegetarian meals; no other special requests"
    )
    assert "meals" in result.missing_fields
    assert "special_requests" in result.missing_fields


def test_airport_transfers_are_transport_not_only_special_requests(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        duration_days=3,
        travelers=2,
    )

    result = svc.understand("Plan a 3-day trip to Goa for 2 people with airport transfers.")

    assert result.extraction.requirements.transport is None
    assert "Airport transfers requested" in (
        result.extraction.requirements.special_requests or ""
    )
    assert "transport" in result.missing_fields


def test_generic_private_transport_maps_to_supported_cab_and_preserves_stops(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Rajasthan",
        travelers=3,
        adults=3,
        travel_date="2027-01-15",
        travel_date_end="2027-01-21",
        requirements=EnquiryRequirements(
            special_requests="Sightseeing in Jaipur, Jodhpur and Udaipur",
        ),
    )

    result = svc.understand(
        "We want to visit Rajasthan from 15 January to 21 January 2027 for "
        "3 adults. Visit Jaipur, Jodhpur and Udaipur with private transportation."
    )

    assert result.extraction.requirements.transport == "Private Cab"
    assert "transport" not in result.missing_fields
    assert result.extraction.requirements.activities == ["Local Sightseeing"]
    assert result.extraction.travel_date == "15/01/27"
    assert result.extraction.travel_date_end == "21/01/27"
    special = result.extraction.requirements.special_requests or ""
    assert "Sightseeing in Jaipur, Jodhpur and Udaipur" in special


def test_total_people_do_not_imply_adults_and_specific_activity_wins(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Kerala",
        duration_days=6,
        travelers=2,
        requirements=EnquiryRequirements(
            activities=["Couple Photography", "Photography", "couple photography"],
        ),
    )

    result = svc.understand("6-day Kerala trip for 2 people with couple photography")

    assert result.extraction.adults == 2
    assert result.extraction.seniors == 0
    assert result.extraction.travelers == 2
    assert result.extraction.requirements.activities == []
    assert "requested activity: couple photography" in (
        result.extraction.requirements.special_requests or ""
    ).casefold()


def test_explicit_traveller_composition_overrides_inconsistent_model_counts(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=8,
        adults=8,
        children=[],
    )

    result = svc.understand("Trip for 2 adults and 2 children aged 6 and 9")

    assert result.extraction.adults == 2
    assert result.extraction.travelers == 4
    assert [child.age for child in result.extraction.children] == [6, 9]


def test_generic_guide_request_asks_for_a_supported_type(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(tour_guide="English Speaking Guide"),
    )

    result = svc.understand("We would like a guide for the trip")

    assert result.extraction.requirements.tour_guide is None
    assert "tour_guide" in result.missing_fields
    question = next(q for q in result.clarifying_questions if q.field == "tour_guide")
    assert question.question == (
        "Which type of tour guide would you prefer: English Speaking Guide, "
        "Local Language Guide, Photography Guide, Adventure Guide, or Optional?"
    )


def test_explicit_local_tour_guide_preserves_guide_type(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(tour_guide="Yes"),
    )

    result = svc.understand("We prefer a local tour guide")

    assert result.extraction.requirements.tour_guide == TourGuide.LOCAL_LANGUAGE
    assert "tour_guide" not in result.missing_fields


@pytest.mark.parametrize(
    ("message", "guide"),
    [
        ("I need an English-speaking tour guide.", TourGuide.ENGLISH),
        ("I need a local language guide.", TourGuide.LOCAL_LANGUAGE),
        ("I need a photography guide.", TourGuide.PHOTOGRAPHY),
        ("I need an adventure guide.", TourGuide.ADVENTURE),
        ("I need an experienced mountain tour guide.", TourGuide.ADVENTURE),
        ("We need a guide for high-altitude trekking.", TourGuide.ADVENTURE),
        ("I prefer an optional guide.", TourGuide.OPTIONAL),
    ],
)
def test_supported_guide_selections_are_canonical(
    patch_gateway,
    mock_gateway,
    message,
    guide,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(tour_guide=guide),
    )

    result = svc.understand(message)

    assert result.extraction.requirements.tour_guide == guide
    assert "tour_guide" not in result.missing_fields


@pytest.mark.parametrize("message", ["We need a Spanish-speaking guide.", "We need a guide."])
def test_unsupported_or_generic_guide_type_requires_clarification(
    patch_gateway,
    mock_gateway,
    message,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(tour_guide="English Speaking Guide"),
    )

    result = svc.understand(message)

    assert result.extraction.requirements.tour_guide is None
    assert "tour_guide" in result.missing_fields


@pytest.mark.parametrize("message", ["We do not need a tour guide.", "No"])
def test_explicit_no_guide_maps_to_optional(patch_gateway, mock_gateway, message):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.requirements.tour_guide == TourGuide.OPTIONAL
    assert "tour_guide" not in result.missing_fields


def test_guide_selection_supplied_in_follow_up(patch_gateway, mock_gateway):
    previous = EnquiryExtraction(
        requirements=EnquiryRequirements(tour_guide=None),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(tour_guide=TourGuide.PHOTOGRAPHY),
    )

    result = svc.understand(
        "Photography guide",
        previous_extraction=previous,
    )

    assert result.extraction.requirements.tour_guide == TourGuide.PHOTOGRAPHY
    assert "tour_guide" not in result.missing_fields


@pytest.mark.parametrize(
    ("reply", "guide"),
    [
        ("local", TourGuide.LOCAL_LANGUAGE),
        ("local language", TourGuide.LOCAL_LANGUAGE),
        ("English", TourGuide.ENGLISH),
        ("photography", TourGuide.PHOTOGRAPHY),
        ("adventure", TourGuide.ADVENTURE),
        ("optional", TourGuide.OPTIONAL),
    ],
)
def test_short_guide_selection_supplied_in_follow_up(
    patch_gateway,
    mock_gateway,
    reply,
    guide,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        reply,
        previous_extraction=EnquiryExtraction(),
        clarification_field="tour_guide",
    )

    assert result.extraction.requirements.tour_guide == guide
    assert "tour_guide" not in result.missing_fields


@pytest.mark.parametrize(
    ("reply", "expected_count"),
    [
        ("thirty", 30),
        ("thirty-five", 35),
        ("in total the traveller count is 30", 30),
        ("total travel count is thirty", 30),
    ],
)
def test_traveler_count_clarification_accepts_words_and_natural_phrasing(
    patch_gateway,
    mock_gateway,
    reply,
    expected_count,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=1,
        adults=1,
        seniors=0,
    )

    result = svc.understand(
        reply,
        previous_extraction=EnquiryExtraction(),
        clarification_field="traveler_names",
    )

    assert result.extraction.travelers == expected_count
    assert result.extraction.adults == expected_count
    assert "traveler_names" in result.missing_fields


@pytest.mark.parametrize(
    ("message", "expected_count"),
    [
        ("There are thirty travellers.", 30),
        ("In total, the traveller count is thirty-five.", 35),
    ],
)
def test_initial_traveler_count_accepts_words(
    patch_gateway,
    mock_gateway,
    message,
    expected_count,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.travelers == expected_count
    assert result.extraction.adults == expected_count


def test_two_named_adults_complete_traveler_names(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        adults=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
        ],
    )

    result = svc.understand("We are Rahul and Priya, two adults.")

    assert "traveler_names" not in result.missing_fields


def test_solo_traveler_without_name_is_asked_for_their_name(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(travelers=1)

    result = svc.understand("I am travelling solo.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert "name, age, and gender" in question.question


def test_unnumbered_family_trip_does_not_infer_solo_from_one_name(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=None,
        adults=None,
        seniors=0,
        traveler_details=[
            TravelerDetail(name="Rahul Sharma", type="adult", age=30, gender="male")
        ],
        budget=EnquiryBudget(amount=250000, currency="INR"),
    )

    result = svc.understand("Family vacation to Goa with Rahul Sharma.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert result.extraction.travelers == 1
    assert result.extraction.adults == 1
    assert result.extraction.trip_type == "family"
    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is None
    assert result.extraction.budget.per_person_amount is None
    assert "only Rahul Sharma is named" in question.question


def test_named_solo_traveler_is_not_asked_for_any_traveler_names(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=1,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male")
        ],
    )

    result = svc.understand("I am travelling solo. My name is Rahul.")

    assert "traveler_names" not in result.missing_fields
    assert all(question.field != "traveler_names" for question in result.clarifying_questions)


def test_name_question_uses_total_when_adult_composition_is_not_explicit(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        adults=2,
    )

    result = svc.understand("I am travelling with my brother.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert result.extraction.adults == 2
    assert "name, age, and gender" in question.question
    assert "remaining two adults" in question.question


def test_all_adult_names_missing_prompts_for_both_names(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        adults=2,
    )

    result = svc.understand("We are two adults.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert "name, age, and gender" in question.question
    assert "remaining two adults" in question.question


def test_one_missing_adult_name_prompts_only_for_remaining_name(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        adults=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male")
        ],
    )

    result = svc.understand("Rahul and one other adult are travelling.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert "name, age, and gender" in question.question
    assert "remaining adult" in question.question


def test_all_adult_and_child_names_required(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": 5}, {"age": 8}],
    )

    result = svc.understand("Two adults and two children are travelling.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert "remaining two adults" in question.question
    assert "remaining two children" in question.question


def test_children_names_are_requested_when_adults_are_named(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": 5}, {"age": 8}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
        ],
    )

    result = svc.understand("Rahul and Priya are adults with two children.")
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")

    assert "name, age, and gender" in question.question
    assert "remaining two children" in question.question


def test_adults_and_children_named_are_complete(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": 5}, {"age": 8}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
            TravelerDetail(name="Aarav", type="child", age=10, gender="male"),
            TravelerDetail(name="Tara", type="child", age=8, gender="female"),
        ],
    )

    result = svc.understand("Rahul and Priya with Aarav and Tara are travelling.")

    assert "traveler_names" not in result.missing_fields


def test_name_count_mismatch_requests_confirmation(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
            TravelerDetail(name="Aarav", type="child"),
        ],
    )

    result = svc.understand("Three names were mentioned.")

    assert "traveler_names" in result.missing_fields
    question = next(q for q in result.clarifying_questions if q.field == "traveler_names")
    assert "3 travellers" in question.question
    assert "two travellers" in question.question


def test_traveler_names_from_follow_up_preserve_previous_names(patch_gateway, mock_gateway):
    previous = EnquiryExtraction(
        travelers=2,
        adults=2,
        trip_type="family",
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male")
        ],
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        traveler_details=[
            TravelerDetail(name="Priya", type="adult", age=28, gender="female")
        ],
    )

    result = svc.understand(
        "Priya is the other adult.",
        previous_extraction=previous,
        clarification_field="traveler_names",
    )

    assert [detail.name for detail in result.extraction.traveler_details] == ["Rahul", "Priya"]
    assert result.extraction.trip_type == "family"
    assert "traveler_names" not in result.missing_fields


def test_large_group_representative_follow_up_preserves_headcount_and_budget(
    patch_gateway,
    mock_gateway,
):
    previous = EnquiryExtraction(
        destination="Goa",
        travelers=12,
        adults=12,
        seniors=0,
        budget=EnquiryBudget(amount=240000, currency="INR", is_per_person=False),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        traveler_details=[
            TravelerDetail(name="Harsh", type="adult", age=30, gender="male")
        ],
    )

    result = svc.understand(
        "Harsh",
        previous_extraction=previous,
        clarification_field="traveler_names",
    )

    assert result.extraction.travelers == 12
    assert [detail.name for detail in result.extraction.traveler_details] == ["Harsh"]
    assert result.extraction.budget is not None
    assert result.extraction.budget.per_person_amount == 20000
    assert "traveler_names" not in result.missing_fields


@pytest.mark.parametrize(
    ("reply", "reply_names", "expected_count"),
    [
        ("25", ["25"], 25),
        ("25, Harsh", ["25", "Harsh"], 25),
        ("25, me", ["25", "me"], 25),
        ("25, myself", ["25", "myself"], 25),
        ("25, me/myself/Harsh", ["25, me/myself/Harsh"], 25),
        ("Harsh, 25", ["Harsh", "25"], 25),
        ("Headcount: 25, Harsh", ["25", "Harsh"], 25),
        ("89", ["89"], 89),
    ],
)
def test_large_group_headcount_clarification_keeps_existing_representative(
    patch_gateway,
    mock_gateway,
    reply,
    reply_names,
    expected_count,
):
    previous = EnquiryExtraction(
        travelers=None,
        traveler_details=[
            TravelerDetail(name="Harsh", type="adult", age=30, gender="male")
        ],
        budget=EnquiryBudget(amount=500000, currency="INR", is_per_person=False),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=2,
        adults=2,
        seniors=0,
        traveler_details=[
            TravelerDetail(name=name, type="adult", age=30, gender="male")
            for name in reply_names
        ],
    )

    result = svc.understand(
        reply,
        previous_extraction=previous,
        clarification_field="traveler_names",
    )

    assert result.extraction.travelers == expected_count
    assert [detail.name for detail in result.extraction.traveler_details] == ["Harsh"]
    assert result.extraction.budget is not None
    assert result.extraction.budget.per_person_amount == pytest.approx(
        500000 / expected_count
    )
    assert "traveler_names" not in result.missing_fields


def test_large_group_headcount_without_any_representative_requests_one(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=1,
        adults=1,
        traveler_details=[TravelerDetail(name="25", type="adult")],
    )

    result = svc.understand(
        "25",
        previous_extraction=EnquiryExtraction(),
        clarification_field="traveler_names",
    )

    assert result.extraction.travelers == 25
    assert result.extraction.traveler_details == []
    assert "traveler_names" in result.missing_fields
    question = next(
        item.question
        for item in result.clarifying_questions
        if item.field == "traveler_names"
    )
    assert "one group representative" in question


def test_traveler_names_follow_up_adds_names_and_recalculates_group_budget(
    patch_gateway,
    mock_gateway,
):
    previous = EnquiryExtraction(
        destination="Goa",
        travelers=1,
        adults=1,
        children=[],
        seniors=0,
        trip_type="family",
        flags=["traveller_count_review"],
        traveler_details=[
            TravelerDetail(name="Rahul Sharma", type="adult", age=30, gender="male")
        ],
        budget=EnquiryBudget(amount=250000, currency="INR"),
        requirements=EnquiryRequirements(
            accommodation="4-Star Hotel",
        ),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        adults=3,
        children=[Child(age=None)],
        seniors=0,
        traveler_details=[
            TravelerDetail(name="Karan", type="adult", age=32, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
            TravelerDetail(name="Aarav", type="adult", age=20, gender="male"),
            TravelerDetail(name="Meera", type="child", age=10, gender="female"),
        ],
    )

    result = svc.understand(
        "Karan, Priya, Aarav and Meera(child), and accommodation is 5 start Hotel",
        previous_extraction=previous,
        clarification_field=["traveler_names", "accommodation"],
    )

    assert [detail.name for detail in result.extraction.traveler_details] == [
        "Rahul Sharma",
        "Karan",
        "Priya",
        "Aarav",
        "Meera",
    ]
    assert result.extraction.travelers == 5
    assert result.extraction.adults == 4
    assert len(result.extraction.children) == 1
    assert result.extraction.requirements.accommodation == "5-Star Hotel"
    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is False
    assert result.extraction.budget.per_person_amount == 50000
    assert "traveler_names" not in result.missing_fields
    assert FIELD_ACCOMMODATION not in result.missing_fields
    assert "traveller_count_review" not in result.extraction.flags


@pytest.mark.parametrize(
    ("is_per_person", "expected_per_person_amount"),
    [(False, 10000), (True, 40000)],
)
def test_traveler_count_follow_up_recalculates_existing_budget(
    patch_gateway,
    mock_gateway,
    is_per_person,
    expected_per_person_amount,
):
    previous = EnquiryExtraction(
        travelers=None,
        budget=EnquiryBudget(
            amount=40000,
            currency="INR",
            is_per_person=is_per_person,
        ),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
            TravelerDetail(name="Aarav", type="adult"),
            TravelerDetail(name="Meera", type="adult"),
        ],
    )

    result = svc.understand(
        "Rahul, Priya, Aarav and Meera.",
        previous_extraction=previous,
        clarification_field="traveler_names",
    )

    assert result.extraction.travelers == 4
    assert result.extraction.budget is not None
    assert result.extraction.budget.is_per_person is is_per_person
    assert result.extraction.budget.per_person_amount == expected_per_person_amount


def test_clarification_answer_does_not_replace_unrelated_extraction_fields(
    patch_gateway,
    mock_gateway,
):
    previous = EnquiryExtraction(
        destination="Goa",
        travelers=None,
        trip_type="family",
        traveler_details=[TravelerDetail(name="Rahul Sharma", type="adult")],
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Mumbai",
        travelers=1,
        trip_type="others",
        traveler_details=[
            TravelerDetail(name="Rahul Sharma", type="adult"),
            TravelerDetail(name="Priya Sharma", type="adult"),
            TravelerDetail(name="Aarav Sharma", type="adult"),
            TravelerDetail(name="Meera Sharma", type="adult"),
        ],
        requirements=EnquiryRequirements(accommodation="4-Star Hotel"),
    )

    result = svc.understand(
        "Rahul Sharma, Priya Sharma, Aarav Sharma and Meera Sharma; "
        "accommodation is a 4-star hotel.",
        previous_extraction=previous,
        clarification_field=["traveler_names", "accommodation"],
    )

    assert result.extraction.destination == "Goa"
    assert result.extraction.travelers == 4
    assert result.extraction.trip_type == "family"
    assert result.extraction.requirements.accommodation == "4-Star Hotel"


def test_meal_clarification_replaces_meals_and_preserves_other_fields(
    patch_gateway,
    mock_gateway,
):
    previous = EnquiryExtraction(
        destination="Goa",
        requirements=EnquiryRequirements(
            meals=["Breakfast"],
            activities=["Scuba Diving"],
        ),
    )
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(meals=["Dinner"]),
    )

    result = svc.understand(
        "Dinner",
        previous_extraction=previous,
        clarification_field="meals",
    )

    assert result.extraction.destination == "Goa"
    assert result.extraction.requirements.meals == ["Dinner"]
    assert result.extraction.requirements.activities == ["Scuba Diving"]


@pytest.mark.parametrize(
    "message",
    [
        "No special requirements.",
        "No special requests.",
        "Nothing additional.",
        "No specific instructions.",
        "Special requests are nothing from my side yet.",
    ],
)
def test_explicit_negative_special_request_answers_are_complete(
    patch_gateway,
    mock_gateway,
    message,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.requirements.special_requests == "No special requests"
    assert "special_requests" not in result.missing_fields


def test_explicit_special_request_is_complete(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(special_requests="Wheelchair-accessible room"),
    )

    result = svc.understand("Please arrange a wheelchair-accessible room.")

    assert "special_requests" not in result.missing_fields


def test_unmentioned_special_requests_remain_missing(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("A trip to Goa.")

    assert "special_requests" in result.missing_fields


def test_description_is_generated_from_sufficient_structured_trip_details(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Goa",
        travelers=2,
    )

    result = svc.understand("Trip to Goa for 2 people")

    assert result.extraction.description == "Trip to Goa; 2 travellers"


def test_activity_destination_mismatch_is_flagged_without_removing_activity(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Rajasthan",
        requirements=EnquiryRequirements(activities=["Gulmarg Gondola"]),
    )

    result = svc.understand("Rajasthan trip with a Gulmarg Gondola ride")

    assert result.extraction.requirements.activities == ["Gulmarg Gondola"]
    assert "activity_destination_review" in result.extraction.flags


def test_equivalent_generic_sightseeing_labels_are_deduplicated(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        requirements=EnquiryRequirements(
            activities=["Backwater Cruise", "Sightseeing", "Local Sightseeing"],
        ),
    )

    result = svc.understand("We would like a backwater cruise and sightseeing")

    assert result.extraction.requirements.activities == ["Local Sightseeing"]
    assert "requested activity: backwater cruise" in (
        result.extraction.requirements.special_requests or ""
    ).casefold()


def test_unmapped_experiences_from_description_are_preserved(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        description=(
            "Adventure trip with activities such as high-altitude sightseeing, "
            "mountain drives, monasteries, village exploration, photography, "
            "camping and stargazing; oxygen support requested."
        ),
        requirements=EnquiryRequirements(
            activities=["Local Sightseeing"],
            special_requests=(
                "Experienced drivers; Camping; Stargazing; Requested activity: Photography"
            ),
        ),
    )

    result = svc.understand(
        "An adventure trip with high-altitude sightseeing, mountain drives, "
        "monasteries, village exploration, photography, camping and stargazing."
    )

    special = result.extraction.requirements.special_requests or ""
    for detail in ("mountain drives", "monasteries", "village exploration"):
        assert detail in special.casefold()
    assert special.casefold().count("camping") == 1
    assert special.casefold().count("stargazing") == 1
    assert special.casefold().count("photography") == 1
    assert "high-altitude sightseeing" not in special.casefold()


def test_explicit_property_preferences_are_extracted_but_not_required(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        "Work trip with my dog; we need an entire apartment that is couple-friendly."
    )

    assert result.extraction.property_preferences == [
        "Travel for Work",
        "Travel with Pets",
        "Entire Apartment",
        "Couple Friendly",
    ]
    assert "property_preferences" not in result.missing_fields


def test_special_requests_deduplicate_pickups_and_sightseeing(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Kerala",
        requirements=EnquiryRequirements(
            special_requests=("pickup at Kochi airport; explore Munnar and Alleppey backwaters"),
        ),
    )

    result = svc.understand(
        "Arrange a private cab from Kochi airport and explore Munnar and Alleppey backwaters."
    )

    special = result.extraction.requirements.special_requests or ""
    assert special.casefold().count("kochi airport") == 1
    assert special.casefold().count("munnar and alleppey backwaters") == 1


def test_hinglish_sightseeing_stops_do_not_leak_into_english_fields(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        description=(
            "Planning a Rajasthan trip from 15 January to 21 January 2027, "
            "exploring Jaipur, Jodhpur and Udaipur, with 3 adults and private "
            "transportation for the entire trip"
        ),
        destination="Rajasthan",
        travel_date="15/01/27",
        travel_date_end="21/01/27",
        travelers=3,
        adults=3,
        requirements=EnquiryRequirements(
            transport="Private Transportation",
            special_requests="Sightseeing in Jaipur, Jodhpur and Udaipur",
        ),
    )

    result = svc.understand(
        "Hum 15 January se 21 January 2027 tak Rajasthan trip plan kar rahe "
        "hain. Hum total 3 adults hain. Hum Jaipur, Jodhpur aur Udaipur "
        "explore karna chahte hain, aur poori trip ke liye private "
        "transportation chahiye."
    )

    assert result.extraction.requirements.special_requests == (
        "Sightseeing in Jaipur, Jodhpur and Udaipur"
    )
    assert "karna chahte hain" not in (result.extraction.description or "")
    assert "poori trip ke liye" not in (result.extraction.description or "")


def test_special_requests_omit_redundant_room_sentence(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Himachal Pradesh",
        requirements=EnquiryRequirements(
            special_requests="Two family rooms, activities suitable for children",
        ),
    )

    result = svc.understand("We need two family rooms in a 4-star hotel with breakfast included.")

    assert result.extraction.requirements.special_requests == (
        "Two family rooms; activities suitable for children"
    )


@pytest.mark.parametrize(
    ("message", "expected_total"),
    [
        ("A retreat for 4 employees.", 4),
        ("A trip for three colleagues.", 3),
        ("A team of five is travelling.", 5),
        ("A family of four members is travelling.", 4),
    ],
)
def test_group_roles_produce_consistent_adult_counts(
    patch_gateway,
    mock_gateway,
    message,
    expected_total,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(message)

    assert result.extraction.travelers == expected_total
    assert result.extraction.adults == expected_total
    assert result.extraction.children == []
    assert result.extraction.seniors == 0


def test_family_friendly_preferences_do_not_classify_travellers(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        "A team of 4 employees wants child-friendly activities and a senior-friendly hotel."
    )

    assert result.extraction.travelers == 4
    assert result.extraction.adults == 4
    assert result.extraction.children == []
    assert result.extraction.seniors == 0


def test_mixed_adult_child_and_senior_counts_match_total(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        "We are 5 people: 2 adults, 2 children aged 5 and 10, and 1 senior citizen."
    )

    assert result.extraction.travelers == 5
    assert result.extraction.adults == 2
    assert [child.age for child in result.extraction.children] == [5, 10]
    assert result.extraction.seniors == 1
    assert "traveller_count_review" not in result.extraction.flags


def test_conflicting_composition_requests_confirmation(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand("We are 5 people: 2 adults and 2 children.")

    assert result.extraction.travelers == 4
    assert result.extraction.adults == 2
    assert len(result.extraction.children) == 2
    assert "traveller_count_review" in result.extraction.flags
    question = next(
        question for question in result.clarifying_questions if question.field == "traveler_names"
    )
    assert "category counts do not match" in question.question


def test_total_budget_calculates_decimal_per_person_amount(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        "Our total budget is ₹3,50,000 for 4 employees."
    )

    assert result.extraction.travelers == 4
    assert result.extraction.budget is not None
    assert result.extraction.budget.amount == 350000
    assert result.extraction.budget.currency == "INR"
    assert result.extraction.budget.is_per_person is False
    assert result.extraction.budget.per_person_amount == 87500


def test_per_person_budget_is_not_divided_again(patch_gateway, mock_gateway):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=4,
        budget=EnquiryBudget(amount=87500, currency="INR", is_per_person=True),
    )

    result = svc.understand("Our budget is ₹87,500 per person for 4 employees.")

    assert result.extraction.budget is not None
    assert result.extraction.budget.amount == 87500
    assert result.extraction.budget.per_person_amount == 87500


def test_total_budget_rounds_half_up_and_skips_missing_travellers(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        travelers=3,
        budget=EnquiryBudget(amount=100, is_per_person=False),
    )

    result = svc.understand("A total budget of 100 for 3 people.")
    assert result.extraction.budget is not None
    assert result.extraction.budget.per_person_amount == 33.33

    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        budget=EnquiryBudget(amount=100, is_per_person=False),
    )
    result = svc.understand("A total budget of 100.")
    assert result.extraction.budget is not None
    assert result.extraction.budget.per_person_amount is None


def test_semantic_synonyms_use_only_existing_categorical_options(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction()

    result = svc.understand(
        "A premium riverside resort for a corporate team outing, with a private SUV, "
        "vegetarian food, conference facilities, customized activities, and a "
        "professional group tour coordinator."
    )
    requirements = result.extraction.requirements
    special = requirements.special_requests or ""

    assert requirements.accommodation == "Luxury Resort"
    assert result.extraction.property_type == "resort"
    assert requirements.transport == "Private SUV"
    assert requirements.tour_guide is None
    assert result.extraction.trip_type == "others"
    assert "riverside location" in special.casefold()
    assert "vegetarian meals" in special.casefold()
    assert "conference facilities" in special.casefold()
    assert "group tour coordinator" in special.casefold()
    assert "tour_guide" in result.missing_fields
    guide_question = next(
        question for question in result.clarifying_questions if question.field == "tour_guide"
    )
    assert "also need a tour guide" in guide_question.question
    assert "activities" not in result.missing_fields


def test_corporate_enquiry_uses_only_relevant_special_requests(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        destination="Rishikesh",
        travel_date="15/03/27",
        travel_date_end="18/03/27",
        duration_days=4,
        travelers=4,
        adults=4,
        budget=EnquiryBudget(
            amount=350000,
            currency="INR",
            is_per_person=False,
        ),
        property_type="resort",
        trip_type="business",
        tags=["business", "luxury"],
        requirements=EnquiryRequirements(
            accommodation="Luxury Resort",
            meals=["Breakfast", "Dinner"],
            transport="Private Transportation",
            activities=["River Rafting", "Local Sightseeing"],
            special_requests=(
                "Private transportation required; professional group tour coordinator "
                "requested; conference facilities needed; group accommodation; "
                "vegetarian meals; customized team activities; camping and bonfire "
                "evenings; team-building activities and group entertainment; "
                "Riverside location; Premium accommodation; Private transportation "
                "requested"
            ),
        ),
    )

    result = svc.understand(
        "We are planning a corporate team outing to Rishikesh from 15 March to "
        "18 March 2027. 4 employees will travel. We want a premium riverside "
        "resort with breakfast and dinner included, private transportation, and a "
        "professional group tour coordinator. We are interested in river rafting, "
        "team-building activities, camping, bonfire evenings, sightseeing, and "
        "group entertainment. Special request for conference facilities, group "
        "accommodation, vegetarian food options, and customized team activities. "
        "Budget is ₹3,50,000 total."
    )

    extraction = result.extraction
    special = extraction.requirements.special_requests or ""
    assert extraction.trip_type == "others"
    assert extraction.requirements.transport == "Private Cab"
    assert "transport" not in result.missing_fields
    assert extraction.requirements.tour_guide is None
    assert "tour_guide" in result.missing_fields
    guide_question = next(
        question for question in result.clarifying_questions if question.field == "tour_guide"
    )
    assert "group tour coordinator" in guide_question.question
    assert extraction.budget is not None
    assert extraction.budget.is_per_person is False
    assert extraction.budget.per_person_amount == 87500
    assert "private transportation" not in special.casefold()
    assert "premium accommodation" not in special.casefold()
    for detail in (
        "professional group tour coordinator",
        "conference facilities",
        "group accommodation",
        "vegetarian meals",
        "customized team activities",
        "camping and bonfire evenings",
        "team-building activities and group entertainment",
        "riverside location",
    ):
        assert detail in special.casefold()


def test_unsupported_categories_are_preserved_as_free_text_not_returned_as_options(
    patch_gateway,
    mock_gateway,
):
    mock_gateway.generate_structured_sync.return_value = EnquiryExtraction(
        trip_type="corporate_retreat",
        flags=["invented_flag"],
        requirements=EnquiryRequirements(
            accommodation="Cabin",
            meals=["Vegetarian Meals"],
            transport="Private Transportation",
            activities=["Candlelight Dinner"],
        ),
    )

    result = svc.understand(
        "A corporate team outing at a riverside cabin with private transportation, "
        "vegetarian food, and a candlelight dinner."
    )
    requirements = result.extraction.requirements
    special = requirements.special_requests or ""

    assert requirements.accommodation is None
    assert requirements.transport == "Private Cab"
    assert requirements.meals == []
    assert requirements.activities == []
    assert result.extraction.trip_type == "others"
    assert result.extraction.flags == []
    assert "Cabin" in special
    assert "Private transportation requested" not in special
    assert "Candlelight Dinner" in special
    assert "activities" not in result.missing_fields
