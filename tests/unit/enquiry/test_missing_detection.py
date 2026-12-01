"""Tests for the deterministic missing-field detection logic."""

from __future__ import annotations

import pytest

from app.capabilities.enquiry.constants import (
    FIELD_ACCOMMODATION,
    FIELD_ACTIVITIES,
    FIELD_BUDGET,
    FIELD_DESCRIPTION,
    FIELD_DESTINATION,
    FIELD_MEALS,
    FIELD_SPECIAL_INSTRUCTIONS,
    FIELD_TOUR_GUIDE,
    FIELD_TRANSPORT,
    FIELD_TRAVEL_DATE,
    FIELD_TRAVEL_DATE_END,
    FIELD_TRAVELER_NAMES,
    MAX_CLARIFYING_QUESTIONS,
    OPTIONAL_FIELDS,
    RECOMMENDED_FIELDS,
    REQUIRED_FIELDS,
)
from app.capabilities.enquiry.schemas import (
    DateFlexibility,
    EnquiryBudget,
    EnquiryExtraction,
    EnquiryRequirements,
    TravelerDetail,
)
from app.capabilities.enquiry.service import (
    detect_missing_fields,
    generate_clarifying_questions,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _full_extraction() -> EnquiryExtraction:
    return EnquiryExtraction(
        title="Test",
        description="A brief description.",
        destination="Manali",
        travel_date="15/12/26",
        travel_date_end="19/12/26",
        duration_days=5,
        duration_nights=4,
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


# ---------------------------------------------------------------------------
# Empty extraction
# ---------------------------------------------------------------------------


def test_empty_extraction_flags_all_nine_required_fields():
    missing = detect_missing_fields(EnquiryExtraction())
    for f in REQUIRED_FIELDS:
        assert f in missing, f"expected {f} in missing"
    for f in RECOMMENDED_FIELDS:
        assert f not in missing, f"optional planning field {f} should not be missing"
    for f in OPTIONAL_FIELDS:
        assert f not in missing, f"optional field {f} should not be missing"


def test_missing_order_starts_with_required():
    missing = detect_missing_fields(EnquiryExtraction())
    # The first len(REQUIRED_FIELDS) items should be required fields,
    # in the REQUIRED_FIELDS order.
    assert missing[: len(REQUIRED_FIELDS)] == list(REQUIRED_FIELDS)


# ---------------------------------------------------------------------------
# Fully populated extraction
# ---------------------------------------------------------------------------


def test_full_extraction_has_no_missing():
    assert detect_missing_fields(_full_extraction()) == []


# ---------------------------------------------------------------------------
# "when" is satisfied by any of travel_date / duration_days / duration_nights
# ---------------------------------------------------------------------------


def test_start_date_does_not_satisfy_missing_end_date():
    e = EnquiryExtraction(travel_date="15/12/26")
    assert FIELD_TRAVEL_DATE_END in detect_missing_fields(e)


def test_duration_does_not_replace_required_start_and_end_dates():
    e = EnquiryExtraction(duration_days=5)
    missing = detect_missing_fields(e)
    assert FIELD_TRAVEL_DATE in missing
    assert FIELD_TRAVEL_DATE_END in missing


def test_duration_nights_do_not_replace_required_dates():
    e = EnquiryExtraction(duration_nights=4)
    assert FIELD_TRAVEL_DATE in detect_missing_fields(e)


# ---------------------------------------------------------------------------
# Requirements-level fields
# ---------------------------------------------------------------------------


def test_requirements_fields_flagged_individually():
    e = EnquiryExtraction(
        destination="Goa",
        travel_date="01/01/26",
        travelers=2,
        description="Short",
        budget=EnquiryBudget(amount=10000),
        requirements=EnquiryRequirements(
            accommodation="Villa",
            # meals, transport, tour_guide, activities, special_requests missing
        ),
    )
    missing = detect_missing_fields(e)
    assert FIELD_MEALS in missing
    assert FIELD_TRANSPORT in missing
    assert FIELD_TOUR_GUIDE in missing
    assert FIELD_ACTIVITIES in missing
    assert FIELD_SPECIAL_INSTRUCTIONS in missing
    assert FIELD_ACCOMMODATION not in missing


def test_empty_description_is_optional():
    e = EnquiryExtraction(description="")
    assert FIELD_DESCRIPTION not in detect_missing_fields(e)


def test_empty_special_requests_are_missing():
    e = EnquiryExtraction(requirements=EnquiryRequirements(special_requests=""))
    assert FIELD_SPECIAL_INSTRUCTIONS in detect_missing_fields(e)


def test_explicit_no_special_requests_requires_confirmation():
    e = EnquiryExtraction(
        requirements=EnquiryRequirements(special_requests="No special requests"),
    )
    assert FIELD_SPECIAL_INSTRUCTIONS in detect_missing_fields(e)


@pytest.mark.parametrize(
    "guide",
    [
        "English Speaking Guide",
        "Local Language Guide",
        "Photography Guide",
        "Adventure Guide",
        "Optional",
    ],
)
def test_supported_tour_guide_values_are_complete(guide):
    e = EnquiryExtraction(requirements=EnquiryRequirements(tour_guide=guide))
    assert FIELD_TOUR_GUIDE not in detect_missing_fields(e)


def test_missing_tour_guide_is_required():
    assert FIELD_TOUR_GUIDE in detect_missing_fields(EnquiryExtraction())


def test_traveler_names_are_required_and_must_match_count():
    incomplete = EnquiryExtraction(travelers=2)
    assert FIELD_TRAVELER_NAMES in detect_missing_fields(incomplete)

    complete = EnquiryExtraction(
        travelers=2,
        adults=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
        ],
    )
    assert FIELD_TRAVELER_NAMES not in detect_missing_fields(complete)


def test_traveler_names_require_the_correct_adult_child_composition():
    e = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": None}, {"age": None}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
            TravelerDetail(name="Aarav", type="adult"),
            TravelerDetail(name="Meera", type="child"),
        ],
    )
    assert FIELD_TRAVELER_NAMES in detect_missing_fields(e)


def test_same_name_can_represent_two_distinct_travelers():
    e = EnquiryExtraction(
        travelers=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Rahul", type="adult"),
        ],
    )
    assert FIELD_TRAVELER_NAMES not in detect_missing_fields(e)


def test_traveler_names_question_asks_only_for_missing_children():
    e = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": None}, {"age": None}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult"),
            TravelerDetail(name="Priya", type="adult"),
        ],
    )
    question = next(
        question
        for question in generate_clarifying_questions([FIELD_TRAVELER_NAMES], e)
    )
    assert question.question == "Please provide the names of the two children travelling with you."


def test_traveler_names_question_asks_for_remaining_adult():
    e = EnquiryExtraction(
        travelers=2,
        adults=2,
        traveler_details=[TravelerDetail(name="Rahul", type="adult")],
    )
    question = generate_clarifying_questions([FIELD_TRAVELER_NAMES], e)[0]
    assert question.question == (
        "Please provide the name of the remaining adult travelling with you."
    )


def test_traveler_names_question_requests_count_when_unknown():
    question = generate_clarifying_questions(
        [FIELD_TRAVELER_NAMES],
        EnquiryExtraction(),
    )[0]
    assert question.question == (
        "Please provide the total number of travellers and each traveller's name."
    )


def test_broad_date_window_does_not_replace_exact_dates():
    e = EnquiryExtraction(
        destination="Kerala",
        duration_days=6,
        travelers=2,
        date_flexibility=DateFlexibility(
            is_flexible=True,
            note="last week of December",
        ),
    )
    missing = detect_missing_fields(e)
    assert FIELD_TRAVEL_DATE in missing
    assert FIELD_TRAVEL_DATE_END in missing


def test_generic_flexibility_note_does_not_replace_exact_dates():
    e = EnquiryExtraction(
        date_flexibility=DateFlexibility(is_flexible=True, note="Dates are flexible"),
    )
    assert FIELD_TRAVEL_DATE in detect_missing_fields(e)


# ---------------------------------------------------------------------------
# Clarifying questions
# ---------------------------------------------------------------------------


def test_clarifying_questions_for_missing_required():
    missing = [FIELD_DESTINATION, FIELD_ACCOMMODATION]
    qs = generate_clarifying_questions(missing)
    assert len(qs) == 2
    assert qs[0].field == FIELD_DESTINATION
    assert qs[1].field == FIELD_ACCOMMODATION
    assert qs[0].question


def test_clarifying_questions_capped_at_max():
    missing = list(REQUIRED_FIELDS) + list(RECOMMENDED_FIELDS)
    qs = generate_clarifying_questions(missing)
    assert len(qs) <= MAX_CLARIFYING_QUESTIONS


def test_clarifying_questions_skips_unknown_fields_but_asks_required_ones():
    qs = generate_clarifying_questions(["not_a_real_field", FIELD_TOUR_GUIDE, FIELD_ACTIVITIES])
    assert [question.field for question in qs] == [FIELD_TOUR_GUIDE, FIELD_ACTIVITIES]


def test_clarifying_questions_include_every_missing_required_field():
    qs = generate_clarifying_questions([FIELD_DESTINATION, FIELD_BUDGET, FIELD_ACCOMMODATION])
    assert [question.field for question in qs] == [FIELD_DESTINATION, FIELD_ACCOMMODATION]


def test_clarifying_questions_include_recommendations_after_required_fields():
    qs = generate_clarifying_questions([FIELD_BUDGET, FIELD_ACCOMMODATION])
    assert [question.field for question in qs] == [FIELD_ACCOMMODATION]


def test_clarifying_questions_empty_input():
    assert generate_clarifying_questions([]) == []
