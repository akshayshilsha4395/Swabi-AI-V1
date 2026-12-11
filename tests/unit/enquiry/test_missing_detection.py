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
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
            TravelerDetail(name="Aarav", type="adult", age=25, gender="male"),
            TravelerDetail(name="Meera", type="adult", age=27, gender="female"),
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


def test_explicit_no_special_requests_is_complete():
    e = EnquiryExtraction(
        requirements=EnquiryRequirements(special_requests="No special requests"),
    )
    assert FIELD_SPECIAL_INSTRUCTIONS not in detect_missing_fields(e)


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
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
        ],
    )
    assert FIELD_TRAVELER_NAMES not in detect_missing_fields(complete)


@pytest.mark.parametrize(
    ("travelers", "named_travelers", "is_missing"),
    [
        (8, 1, True),
        (9, 0, True),
        (9, 1, False),
    ],
)
def test_large_groups_require_only_one_representative_name(
    travelers,
    named_travelers,
    is_missing,
):
    extraction = EnquiryExtraction(
        travelers=travelers,
        traveler_details=[
            TravelerDetail(
                name=f"Traveller {index}",
                type="adult",
                age=30,
                gender="male",
            )
            for index in range(named_travelers)
        ],
    )

    assert (FIELD_TRAVELER_NAMES in detect_missing_fields(extraction)) is is_missing


def test_large_group_name_question_requests_one_representative():
    extraction = EnquiryExtraction(travelers=9)

    question = generate_clarifying_questions(
        [FIELD_TRAVELER_NAMES],
        extraction,
    )[0]

    assert "name, age, and gender" in question.question
    assert "no other traveller profiles are needed" in question.question


def test_large_group_count_review_question_does_not_request_every_name():
    extraction = EnquiryExtraction(
        travelers=9,
        adults=8,
        seniors=0,
        flags=["traveller_count_review"],
        traveler_details=[
            TravelerDetail(name="Harsh", type="adult", age=30, gender="male")
        ],
    )

    question = generate_clarifying_questions(
        [FIELD_TRAVELER_NAMES],
        extraction,
    )[0]

    assert "one group representative's name, age, and gender" in question.question
    assert "No other" in question.question


def test_traveler_names_require_the_correct_adult_child_composition():
    e = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": None}, {"age": None}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
            TravelerDetail(name="Aarav", type="adult", age=10, gender="male"),
            TravelerDetail(name="Meera", type="child", age=8, gender="female"),
        ],
    )
    assert FIELD_TRAVELER_NAMES in detect_missing_fields(e)


def test_same_name_can_represent_two_distinct_travelers():
    e = EnquiryExtraction(
        travelers=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
        ],
    )
    assert FIELD_TRAVELER_NAMES not in detect_missing_fields(e)


def test_traveler_names_question_asks_only_for_missing_children():
    e = EnquiryExtraction(
        travelers=4,
        adults=2,
        children=[{"age": None}, {"age": None}],
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male"),
            TravelerDetail(name="Priya", type="adult", age=28, gender="female"),
        ],
    )
    question = next(
        question
        for question in generate_clarifying_questions([FIELD_TRAVELER_NAMES], e)
    )
    assert "name, age, and gender" in question.question
    assert "remaining two children" in question.question


def test_traveler_names_question_asks_for_remaining_adult():
    e = EnquiryExtraction(
        travelers=2,
        adults=2,
        traveler_details=[
            TravelerDetail(name="Rahul", type="adult", age=30, gender="male")
        ],
    )
    question = generate_clarifying_questions([FIELD_TRAVELER_NAMES], e)[0]
    assert "name, age, and gender" in question.question
    assert "remaining adult" in question.question


def test_traveler_names_question_requests_count_when_unknown():
    question = generate_clarifying_questions(
        [FIELD_TRAVELER_NAMES],
        EnquiryExtraction(),
    )[0]
    assert "name, age, and gender" in question.question
    assert "group has 8 or fewer" in question.question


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
    assert [question.field for question in qs] == [
        FIELD_DESTINATION,
        FIELD_ACCOMMODATION,
        FIELD_BUDGET,
    ]


def test_clarifying_questions_include_recommendations_after_required_fields():
    qs = generate_clarifying_questions([FIELD_BUDGET, FIELD_ACCOMMODATION])
    assert [question.field for question in qs] == [FIELD_ACCOMMODATION, FIELD_BUDGET]


def test_unknown_budget_is_asked_but_provided_budget_is_not():
    unknown_budget_questions = generate_clarifying_questions(
        [],
        EnquiryExtraction(budget=EnquiryBudget()),
    )
    provided_budget_questions = generate_clarifying_questions(
        [],
        EnquiryExtraction(budget=EnquiryBudget(amount=50000)),
    )

    assert [question.field for question in unknown_budget_questions] == [FIELD_BUDGET]
    assert provided_budget_questions == []


def test_clarifying_questions_empty_input():
    assert generate_clarifying_questions([]) == []
