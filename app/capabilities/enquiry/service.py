"""Enquiry Understanding orchestrator.

Steps:
    1. Call the LLM via LLMGateway.generate_structured_sync.
    2. Validate against EnquiryExtraction.
    3. Reject unsupported exact dates and apply the currency hint if needed.
    4. Deterministically compute missing required and recommended fields.
    5. Ask about missing required fields first; defer recommendations until
       the core trip details are known.
    6. Assemble the response with a completeness score.

Synchronous, matching Chat Safety.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

from app.capabilities.enquiry.constants import (
    FIELD_ACCOMMODATION,
    FIELD_ACTIVITIES,
    FIELD_BUDGET,
    FIELD_DESTINATION,
    FIELD_DURATION,
    FIELD_MEALS,
    FIELD_SPECIAL_INSTRUCTIONS,
    FIELD_TOUR_GUIDE,
    FIELD_TRANSPORT,
    FIELD_TRAVEL_DATE,
    FIELD_TRAVEL_DATE_END,
    FIELD_TRAVELER_NAMES,
    FIELD_TRAVELERS,
    FIELD_WHEN,
    KNOWN_ACTIVITIES,
    LARGE_GROUP_TRAVELER_THRESHOLD,
    MAX_CLARIFYING_QUESTIONS,
    REQUIRED_FIELDS,
    UNCONFIRMED_NEGATIVE_VALUES,
    Accommodation,
    EnquiryFlag,
    Meal,
    PropertyType,
    TourGuide,
    Transport,
    TripType,
)
from app.capabilities.enquiry.prompts import (
    ENQUIRY_PROMPT_VERSION,
    ENQUIRY_SYSTEM_PROMPT,
)
from app.capabilities.enquiry.schemas import (
    Child,
    ClarificationQuestion,
    DateFlexibility,
    EnquiryBudget,
    EnquiryExtraction,
    EnquiryUnderstandResponse,
    TravelerDetail,
)
from app.llm.gateway import LLMGateway

logger = logging.getLogger(__name__)

_MONTH = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_SHARED_MONTH_DATE_RANGE = (
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s*(?:to|through|until|[-–])\s*"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})\b"
)
_SHARED_MONTH_DATE_RANGE_PATTERN = re.compile(_SHARED_MONTH_DATE_RANGE, re.IGNORECASE)
_EXPLICIT_DATE_PATTERN = re.compile(
    rf"\b(?:"
    rf"\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?|"
    rf"\d{{1,2}}-\d{{1,2}}-\d{{2,4}}|"
    rf"{_SHARED_MONTH_DATE_RANGE}|"
    rf"(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})|"
    rf"(?:the\s+)?(?:day\s+after\s+tomorrow|tomorrow|today)|"
    rf"(?:in|after)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    rf"(?:days?|weeks?)|"
    rf"(?:(?:next|this|coming|upcoming|on)\s+)"
    rf"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|"
    rf"(?:this|next|coming|upcoming)\s+weekend|"
    rf"(?:first|second|third|fourth|last)\s+"
    rf"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+of\s+(?:{_MONTH})"
    rf")\b",
    re.IGNORECASE,
)
_EXPLICIT_DATE_RANGE_PATTERN = re.compile(
    rf"\b(?:from\s+)?(?:"
    rf"(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})|"
    rf"\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?|"
    rf"\d{{1,2}}-\d{{1,2}}-\d{{2,4}}"
    rf")\s*(?:to|through|until|[-–])\s*"
    rf"(?:(?:{_MONTH})\s*)?\d{{1,2}}(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_WEEKEND_PATTERN = re.compile(
    r"\b(?:this|next|coming|upcoming)\s+weekend\b",
    re.IGNORECASE,
)
_BROAD_DATE_PATTERN = re.compile(
    rf"\b(?:"
    rf"(?:early|mid|late|beginning|start|end)\s+(?:part\s+of\s+)?(?:{_MONTH})|"
    rf"(?:first|second|third|fourth|last)\s+week\s+(?:of|in)\s+(?:{_MONTH})|"
    rf"(?:first|last)\s+weekend\s+(?:of|in)\s+(?:{_MONTH})|"
    rf"(?:(?:first|last)\s+week\s+of\s+)?(?:{_MONTH})|"
    rf"(?:this|next|coming|upcoming)?\s*weekend|"
    rf"(?:Christmas|New\s+Year(?:'s)?|Easter|holiday\s+season|"
    rf"summer|winter|spring|autumn|fall|monsoon)|"
    rf"(?:in|after)\s+\d+\s+(?:days?|weeks?|months?)"
    rf")\b",
    re.IGNORECASE,
)
_STAR_RATING_PATTERN = re.compile(
    r"\b([3-5])\s*[- ]?\s*star(?:t(?=\s+hotel\b))?\b",
    re.IGNORECASE,
)
_FLEX_WINDOW_PATTERN = re.compile(
    r"\bflexible\b[^.;]{0,80}?(?:\b(?:by|within|plus\s+or\s+minus)\s*|(?:\+/-|±)\s*)"
    r"(\d+)(?:\s*(?:-|to)\s*(\d+))?\s*days?\b",
    re.IGNORECASE,
)
_ROOM_COUNT_PATTERN = re.compile(
    r"\b(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten|single)\s+"
    r"(?:(?P<family>family)\s+)?rooms?\b",
    re.IGNORECASE,
)
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_COUNT_UNDER_100_PATTERN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_COUNT_WORD_PATTERN = (
    rf"(?:{_COUNT_UNDER_100_PATTERN}|"
    rf"(?:one|two|three|four|five|six|seven|eight|nine)\s+hundred"
    rf"(?:\s+(?:and\s+)?{_COUNT_UNDER_100_PATTERN})?)"
)
_COUNT_TOKEN_PATTERN = (
    rf"(?:\d+|couple|pair|(?:a\s+)?dozen|{_COUNT_WORD_PATTERN})"
)


def _parse_count(value: str) -> int:
    """Parse a numeric or English cardinal count (up to 999)."""
    normalized = value.casefold().replace("-", " ").strip()
    if normalized.isdigit():
        return int(normalized)
    if normalized in {"couple", "pair"}:
        return 2
    if normalized in {"dozen", "a dozen"}:
        return 12

    total = 0
    current = 0
    for word in normalized.split():
        if word == "and":
            continue
        if word == "hundred":
            total += max(current, 1) * 100
            current = 0
        else:
            current += _NUMBER_WORDS[word]
    return total + current


_QUESTION_TEMPLATES: dict[str, str] = {
    FIELD_DESTINATION: "Where would you like to go?",
    FIELD_WHEN: "When are you planning to travel, and for how long?",
    FIELD_DURATION: "How many nights and days?",
    FIELD_TRAVEL_DATE: "What date would you like to start your trip?",
    FIELD_TRAVEL_DATE_END: "What date would you like to end your trip?",
    FIELD_TRAVELERS: "How many travellers?",
    FIELD_BUDGET: "Do you have a budget range in mind?",
    FIELD_ACCOMMODATION: "Please choose an accommodation option: 3-Star Hotel, 4-Star Hotel, 5-Star Hotel, Luxury Resort, Houseboat, Homestay, or Villa.",
    FIELD_TRANSPORT: "What transport would you prefer?",
    FIELD_MEALS: (
        "Which meal option would you prefer: Breakfast, Lunch, Dinner, or All Meals?"
    ),
    FIELD_TOUR_GUIDE: (
        "Which type of tour guide would you prefer: English Speaking Guide, "
        "Local Language Guide, Photography Guide, Adventure Guide, or Optional?"
    ),
    FIELD_ACTIVITIES: "What sightseeing or activities would you like to include?",
    FIELD_SPECIAL_INSTRUCTIONS: "Do you have any special requirements or travel instructions, or should we proceed without any special requests?",
    FIELD_TRAVELER_NAMES: (
        "Please provide each traveller's name, age, and gender "
        "(Male, Female, or Other)."
    ),
}

_NEGATIVE_CONFIRMATION_TEMPLATES: dict[str, str] = {
    FIELD_ACCOMMODATION: "Please confirm that you do not require accommodation for this trip.",
    FIELD_TRANSPORT: "Please confirm that you do not require transportation for this trip.",
    FIELD_MEALS: "Please confirm that you do not require any meal arrangement.",
    FIELD_TOUR_GUIDE: "Please confirm that you would prefer to travel without a tour guide.",
}


def _parse_extracted_date(value: str | None) -> date | None:
    """Parse supported model date formats into the API's date representation."""
    if not value:
        return None

    for fmt in (
        "%d/%m/%y",
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d-%m-%y",
        "%d %B %Y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue

    return None


def _validate_date_values(extraction: EnquiryExtraction) -> None:
    """Reject malformed dates and impossible date ordering."""
    start = _parse_extracted_date(extraction.travel_date)
    end = _parse_extracted_date(extraction.travel_date_end)

    if extraction.travel_date and start is None:
        extraction.travel_date = None
    elif start:
        extraction.travel_date = start.strftime("%d/%m/%y")

    if extraction.travel_date_end and end is None:
        extraction.travel_date_end = None
    elif end:
        extraction.travel_date_end = end.strftime("%d/%m/%y")

    if start and end and end < start:
        extraction.travel_date = None
        extraction.travel_date_end = None
        return

    # A date range is explicit trip information. Derive duration only
    # when the user/model has not already supplied a duration.
    if start and end:
        range_days = (end - start).days + 1
        range_nights = (end - start).days

        if extraction.duration_days is None:
            extraction.duration_days = range_days

        if extraction.duration_nights is None:
            extraction.duration_nights = range_nights


def _message_supports_numeric_date(message: str, value: date | None) -> bool:
    """Check date evidence using Unicode digits, independent of language.

    The model translates month names into the API's numeric date format.  This
    guard must therefore not depend on an English month-name regex: ``जनवरी``,
    ``janvier``, and ``January`` can all accompany the same numeric day/year.
    ``int`` accepts Unicode decimal digits, including Devanagari and Arabic-
    Indic numerals.
    """
    if value is None:
        return False

    numbers: set[int] = set()
    for token in re.findall(r"\d+", message):
        try:
            numbers.add(int(token))
        except ValueError:
            continue

    return value.day in numbers and (value.year in numbers or value.year % 100 in numbers)


def _build_enquiry_title(extraction: EnquiryExtraction) -> str:
    """Build a short, consistent title from extracted trip information."""
    destination = (extraction.destination or "").strip()
    trip_type = (extraction.trip_type or "").strip().casefold()

    trip_labels = {
        "honeymoon": "honeymoon",
        "romantic": "romantic",
        "family": "family",
        "adventure": "adventure",
        "business": "business",
        "friends": "friends",
    }

    descriptor = trip_labels.get(trip_type)
    if descriptor is None:
        descriptor = next(
            (label for value, label in trip_labels.items() if value in extraction.tags),
            None,
        )

    if extraction.duration_days:
        duration = f"{extraction.duration_days}-Day"
    elif extraction.duration_nights:
        duration = f"{extraction.duration_nights}-Night"
    else:
        duration = None

    parts = [part for part in (duration, descriptor) if part]

    if destination:
        if parts:
            # ``str.capitalize`` lowercases every following character, which
            # makes titles such as ``6-day honeymoon`` inconsistent. Capitalize
            # only the leading duration/descriptor instead.
            title_prefix = " ".join(parts)
            return f"{title_prefix[:1].upper()}{title_prefix[1:]} trip to {destination}"
        return f"Trip to {destination}"

    if parts:
        return f"{' '.join(parts).capitalize()} trip"

    return "Travel enquiry"


# Missing field detection — deterministic


def _apply_date_guard(message: str, extraction: EnquiryExtraction) -> None:
    """Keep only dates supported by the user's message."""
    model_start = _parse_extracted_date(extraction.travel_date)
    model_end = _parse_extracted_date(extraction.travel_date_end)

    # First accept an exact date when its day and year are explicitly present
    # in any Unicode numeral system. English-only date patterns remain below
    # for relative dates and broad-period handling.
    if _message_supports_numeric_date(message, model_start):
        if model_end is not None and not _message_supports_numeric_date(message, model_end):
            extraction.travel_date_end = None
        _validate_date_values(extraction)
        return

    date_expressions = list(_EXPLICIT_DATE_PATTERN.finditer(message))
    weekend = _WEEKEND_PATTERN.search(message) is not None

    has_date_range = (
        len(date_expressions) > 1
        or weekend
        or _SHARED_MONTH_DATE_RANGE_PATTERN.search(message) is not None
        or _EXPLICIT_DATE_RANGE_PATTERN.search(message) is not None
    )

    if not date_expressions:
        extraction.travel_date = None
        extraction.travel_date_end = None

        broad_period = _BROAD_DATE_PATTERN.search(message)
        if broad_period is None:
            if extraction.date_flexibility is not None:
                extraction.date_flexibility.note = None
            return

        flexibility = extraction.date_flexibility
        if flexibility is None:
            extraction.date_flexibility = DateFlexibility(
                is_flexible=True,
                note=broad_period.group().strip(),
            )
        else:
            flexibility.is_flexible = True
            flexibility.window_days = None
            flexibility.note = broad_period.group().strip()
        return

    # A single start date must never produce an invented end date.
    if not has_date_range:
        extraction.travel_date_end = None

    _validate_date_values(extraction)


def _has_date_window(extraction: EnquiryExtraction) -> bool:
    note = extraction.date_flexibility.note if extraction.date_flexibility is not None else None
    return bool(
        note and (_BROAD_DATE_PATTERN.search(note) or _EXPLICIT_DATE_RANGE_PATTERN.search(note))
    )


def _apply_flexibility_window(message: str, extraction: EnquiryExtraction) -> None:
    match = _FLEX_WINDOW_PATTERN.search(message)
    if match is None:
        return

    flexibility = extraction.date_flexibility or DateFlexibility()
    flexibility.is_flexible = True
    flexibility.window_days = int(match.group(2) or match.group(1))
    phrase = match.group().strip()
    if flexibility.note and phrase.casefold() not in flexibility.note.casefold():
        flexibility.note = f"{flexibility.note}; {phrase}"
    elif not flexibility.note:
        flexibility.note = phrase
    extraction.date_flexibility = flexibility


def _append_unique(values: list[str], value: str) -> None:
    if value.casefold() not in {item.casefold() for item in values}:
        values.append(value)


def _append_special_request(current: str, detail: str) -> str:
    if detail.casefold() in current.casefold():
        return current
    return f"{current}; {detail}".strip("; ")


def _normalize_special_requests(value: str) -> str | None:
    """Remove malformed and equivalent request details from model output."""
    normalized: list[str] = []
    seen: set[str] = set()

    for raw_detail in value.split(";"):
        detail = re.sub(r"\s+", " ", raw_detail).strip(" ,.")
        room_and_preference = re.match(
            r"^((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) "
            r"(?:family )?rooms?),\s*(.+)$",
            detail,
            re.IGNORECASE,
        )
        details = list(room_and_preference.groups()) if room_and_preference else [detail]

        for detail in details:
            is_invalid_dropoff = re.match(
                r"^drop-off at (?:visit|explore|see|tour)\b",
                detail,
                re.IGNORECASE,
            )
            if not detail or is_invalid_dropoff:
                continue

            pickup = re.match(r"^pick(?:up)?\s+(?:at|from)\s+(.+)$", detail, re.IGNORECASE)
            sightseeing = re.match(
                r"^(?:explore|visiting|sightseeing in)\s+(.+)$",
                detail,
                re.IGNORECASE,
            )
            if pickup:
                location = pickup.group(1).strip()
                detail = f"Pickup from {location}"
                key = f"pickup:{location.casefold()}"
            elif sightseeing:
                stops = sightseeing.group(1).strip()
                detail = f"Sightseeing in {stops}"
                key = f"sightseeing:{stops.casefold()}"
            else:
                key = detail.casefold()

            if key not in seen:
                seen.add(key)
                normalized.append(detail)

    room_only = [
        detail
        for detail in normalized
        if re.fullmatch(
            r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) "
            r"(?:family )?rooms?",
            detail,
            re.IGNORECASE,
        )
    ]
    if room_only:
        normalized = [
            detail
            for detail in normalized
            if not any(detail.casefold().startswith(f"{room.casefold()} in ") for room in room_only)
        ]

    return "; ".join(normalized) or None


def _remove_special_request_details(
    extraction: EnquiryExtraction,
    pattern: str,
) -> None:
    current = extraction.requirements.special_requests
    if not current:
        return
    details = [
        detail.strip(" ,.")
        for detail in current.split(";")
        if detail.strip(" ,.")
        and not re.fullmatch(pattern, detail.strip(" ,."), re.IGNORECASE)
    ]
    extraction.requirements.special_requests = _normalize_special_requests(
        "; ".join(details)
    )


def _generic_private_transport_requested(message: str) -> bool:
    return bool(
        re.search(r"\bprivate\s+transport(?:ation)?\b", message, re.IGNORECASE)
        and not re.search(
            r"\b(?:suv|cab|taxi|sedan|tempo\s+traveller|12[- ]seater|"
            r"coach|bus|van|shuttle)\b",
            message,
            re.IGNORECASE,
        )
    )


def _shared_coach_transport_requested(message: str) -> bool:
    if re.search(
        r"\bshared\s+(?:coach|bus|shuttle)\b|\bgroup\s+shuttle\b",
        message,
        re.IGNORECASE,
    ):
        return True
    return bool(
        re.search(r"\bshared\s+transport(?:ation)?\b", message, re.IGNORECASE)
        and not re.search(
            r"\b(?:cab|taxi|car|van|suv|sedan|tempo\s+travell?er|motorcycle)\b",
            message,
            re.IGNORECASE,
        )
    )


def _tempo_traveller_12_seater_requested(message: str) -> bool:
    normalized = message.casefold()
    tempo = r"tempo\s+travell?er"
    capacity = r"12\s*[- ]?\s*(?:seater|seats?|passengers?)"
    return bool(
        re.search(rf"\b{tempo}\b[^.!?]{{0,30}}\b{capacity}\b", normalized)
        or re.search(rf"\b{capacity}\b[^.!?]{{0,30}}\b{tempo}\b", normalized)
    )


def _preserve_transport_specifications(
    message: str,
    extraction: EnquiryExtraction,
) -> None:
    drive_match = re.search(
        r"\b(?:4\s*[x×]\s*4|4wd|four[- ]wheel[- ]drive|all[- ]wheel[- ]drive)\b",
        message,
        re.IGNORECASE,
    )
    if drive_match is None:
        return

    context = message[
        max(0, drive_match.start() - 40) : min(len(message), drive_match.end() + 40)
    ]
    if not re.search(r"\b(?:suv|vehicle|car|transport|drive|driving)\b", context, re.IGNORECASE):
        return

    special_requests = extraction.requirements.special_requests or ""
    if re.search(
        r"\b(?:4\s*[x×]\s*4|4wd|four[- ]wheel[- ]drive|all[- ]wheel[- ]drive)\b",
        special_requests,
        re.IGNORECASE,
    ):
        return

    drive_type = drive_match.group().casefold()
    if re.search(r"\bsuv\b", context, re.IGNORECASE):
        detail = (
            "4x4 SUV requested"
            if re.search(r"\b4\s*[x×]\s*4\b", drive_type)
            else "4WD SUV requested"
            if drive_type == "4wd"
            else "Four-wheel-drive SUV requested"
        )
    else:
        detail = (
            "4x4 vehicle requested"
            if re.search(r"\b4\s*[x×]\s*4\b", drive_type)
            else "4WD vehicle requested"
            if drive_type == "4wd"
            else "Four-wheel-drive vehicle requested"
        )
    _append_requirement_detail(extraction, detail)


def _activity_is_categorized(item: str, categories: set[str]) -> bool:
    normalized = item.casefold()
    if normalized in categories:
        return True

    category_patterns = {
        "Local Sightseeing": r"\bsightseeing\b",
        "Trekking": r"\btrek(?:king)?\b",
        "Skiing": r"\bski(?:ing)?\b",
        "Paragliding": r"\bparaglid(?:e|ing)\b",
        "River Rafting": r"\b(?:river\s+)?raft(?:ing)?\b",
        "Scuba Diving": r"\bscuba\s+div(?:e|ing)\b",
        "Shikara Ride": r"\bshikara\b",
        "Gulmarg Gondola": r"\bgulmarg\s+gondola\b",
        "Houseboat Stay": r"\bhouse\s*boat\s+stay\b",
        "Camel Safari": r"\bcamel\s+safari\b",
    }
    return any(
        category.casefold() in categories and re.search(pattern, normalized)
        for category, pattern in category_patterns.items()
    )


def _preserve_unmapped_activity_details(extraction: EnquiryExtraction) -> None:
    description = extraction.description or ""
    category_match = re.search(
        r"\bactivities?\s+(?:include|including|such as|like)\s+"
        r"(?P<items>[^.;!?]+)",
        description,
        re.IGNORECASE,
    )
    if category_match is None:
        return

    categories = {activity.casefold() for activity in extraction.requirements.activities}
    existing_special = (
        extraction.requirements.special_requests or ""
    ).casefold()
    for raw_item in re.split(
        r"\s*,\s*|\s+\band\b\s+|\s*&\s*",
        category_match.group("items"),
        flags=re.IGNORECASE,
    ):
        item = raw_item.strip(" ,.")
        if (
            not item
            or _activity_is_categorized(item, categories)
            or item.casefold() in existing_special
        ):
            continue
        detail = f"Requested activity: {item[0].upper()}{item[1:]}"
        _append_requirement_detail(extraction, detail)


def _preserve_extraction_details(extraction: EnquiryExtraction) -> None:
    """Add only deterministic, language-neutral derived details.

    Do not copy prose from the user's message here. The LLM translates and
    extracts free-text details for every supported input language; replaying a
    substring from the original request can reintroduce its source language.
    """
    summary = extraction.description
    details: list[str] = []

    if summary and extraction.travelers is None:
        summary = re.sub(
            r"(?:\s*[;,]\s*)?(?:for\s+)?"
            r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"travell?ers?\b",
            "",
            summary,
            flags=re.IGNORECASE,
        )
        summary = re.sub(r"\s+", " ", summary).strip(" ,;.")

    if summary is None and extraction.destination:
        summary = f"Trip to {extraction.destination}"
    elif summary is None and extraction.duration_days:
        summary = f"{extraction.duration_days}-day trip"
    elif summary is None and extraction.travelers is not None:
        summary = f"Trip for {extraction.travelers} travellers"

    if summary is None:
        return

    if extraction.travel_date and extraction.travel_date_end:
        details.append(f"from {extraction.travel_date} to {extraction.travel_date_end}")
    elif extraction.duration_days:
        details.append(f"{extraction.duration_days}-day trip")

    if extraction.travelers is not None:
        details.append(f"{extraction.travelers} travellers")

    if extraction.adults is not None and (extraction.children or (extraction.seniors or 0) > 0):
        ages = [str(child.age) for child in extraction.children if child.age is not None]
        if extraction.children:
            composition = f"{extraction.adults} adults and {len(extraction.children)} children"
        else:
            composition = f"{extraction.adults} adults"
        if ages:
            composition += f" (ages {', '.join(ages)})"
        if (extraction.seniors or 0) > 0:
            composition += f", and {extraction.seniors} senior"
            if extraction.seniors != 1:
                composition += "s"
        summary = re.sub(
            r"\b\d+\s+adults?\s+and\s+\d+\s+children?"
            r"(?:\s*\(ages[^)]*\))?",
            composition,
            summary,
            count=1,
            flags=re.IGNORECASE,
        )
        if composition.casefold() not in summary.casefold():
            details.append(composition)

    if details:
        for detail in details:
            if detail.casefold() not in summary.casefold():
                summary = f"{summary.rstrip(' .;')}; {detail}"
    extraction.description = summary


def _apply_semantic_preservation(
    message: str,
    extraction: EnquiryExtraction,
    *,
    clarification_fields: list[str] | None = None,
) -> None:
    """Preserve high-signal trip intent and experience details in existing fields."""
    normalized = message.casefold()
    req = extraction.requirements
    has_resort = re.search(r"\bresorts?\b", message, re.IGNORECASE) is not None
    has_hotel = re.search(r"\bhotels?\b", message, re.IGNORECASE) is not None
    has_houseboat = re.search(r"\bhouse\s*boats?\b", message, re.IGNORECASE) is not None
    has_homestay = re.search(r"\bhomestays?\b", message, re.IGNORECASE) is not None
    has_villa = re.search(r"\bvillas?\b", message, re.IGNORECASE) is not None
    villa_in_special_request = has_villa and re.search(
        r"\bspecial requests?\b[^.!?]*\bvillas?\b",
        message,
        re.IGNORECASE,
    ) is not None
    if villa_in_special_request:
        has_villa = False

    _preserve_extraction_details(extraction)
    _apply_explicit_negative_preferences(message, extraction)
    _preserve_vegetarian_meals(message, extraction)
    _validate_tour_guide_evidence(message, extraction, clarification_fields)
    if villa_in_special_request:
        villa_request = (
            "Private villa with a swimming pool"
            if re.search(
                r"\bprivate\s+villas?\b[^.!?]*\bswimming\s+pool\b"
                r"|\bswimming\s+pool\b[^.!?]*\bprivate\s+villas?\b",
                message,
                re.IGNORECASE,
            )
            else "Private villa"
        )
        _append_requirement_detail(extraction, villa_request)
    if re.search(r"\binterconnected\s+rooms?\b", message, re.IGNORECASE):
        _append_requirement_detail(extraction, "Interconnected rooms")
    if (
        re.search(r"\b(?:tour\s+)?guide\b", message, re.IGNORECASE)
        and req.tour_guide is None
        and not re.search(r"\b(?:no|without|don't need|do not need)\s+(?:a\s+)?guide\b", normalized)
    ):
        req.special_requests = _append_special_request(
            req.special_requests or "",
            "Tour guide requested",
        )
    _extract_property_preferences(message, extraction)
    _infer_city_sightseeing(message, extraction)

    if re.search(r"\bhoneymoon\b", normalized):
        extraction.trip_type = TripType.HONEYMOON.value
    elif re.search(
        r"\bfamil(?:y|ies)\s+(?:trip|holiday|vacation|outing|members|of)\b"
        r"|\bwith\s+(?:my\s+|our\s+|the\s+)?famil(?:y|ies)\b",
        normalized,
    ):
        extraction.trip_type = TripType.FAMILY.value
        _append_unique(extraction.tags, "family")
    elif re.search(
        r"\b(?:business|work|corporate|company|office)\s+"
        r"(?:team\s+)?(?:trip|travel|outing|retreat)\b"
        r"|\bteam[- ]building\s+(?:trip|retreat|outing)\b",
        normalized,
    ):
        extraction.trip_type = TripType.BUSINESS.value
        _append_unique(extraction.tags, "business")
    elif re.search(r"\badventure\s+(?:trip|holiday|vacation)\b", normalized):
        extraction.trip_type = TripType.ADVENTURE.value
        _append_unique(extraction.tags, "adventure")
    elif re.search(r"\b(?:friends|group of friends)\s+(?:trip|holiday|vacation)\b", normalized):
        extraction.trip_type = TripType.FRIENDS.value
        _append_unique(extraction.tags, "friends")
    elif re.search(r"\bromantic\b", normalized):
        extraction.trip_type = TripType.ROMANTIC.value

    for descriptor in ("honeymoon", "romantic", "luxury", "peaceful"):
        if re.search(rf"\b{descriptor}\b", normalized):
            _append_unique(extraction.tags, descriptor)

    ratings = list(dict.fromkeys(_STAR_RATING_PATTERN.findall(message)))

    accommodation_type_count = sum(
        (has_hotel, has_resort, has_houseboat, has_homestay, has_villa)
    )
    if has_hotel and has_resort:
        extraction.property_type = (
            PropertyType.HOTEL_RESORT_AND_HOUSEBOAT.value
            if has_houseboat
            else PropertyType.HOTEL_AND_RESORT.value
        )
    elif has_resort and has_houseboat:
        extraction.property_type = PropertyType.RESORT_AND_HOUSEBOAT.value
    elif accommodation_type_count > 1:
        extraction.property_type = PropertyType.OTHER.value
    if accommodation_type_count > 1:
        available_choices: list[str] = []
        has_luxury_qualifier = bool(
            re.search(r"\b(?:luxury|premium|upscale|high[- ]end)\b", normalized)
        )
        if has_resort and not ratings and has_luxury_qualifier:
            available_choices.append(Accommodation.LUXURY_RESORT.value)
        if has_houseboat:
            available_choices.append(Accommodation.HOUSEBOAT.value)
        if has_homestay:
            available_choices.append(Accommodation.HOMESTAY.value)
        if has_villa:
            available_choices.append(Accommodation.VILLA.value)
        req.accommodation = (
            available_choices[0]
            if has_hotel and not ratings and len(available_choices) == 1
            else None
        )
    elif has_hotel:
        req.accommodation = (
            " or ".join(f"{rating}-Star Hotel" for rating in ratings)
            if ratings
            else (
                Accommodation.FIVE_STAR_HOTEL.value
                if re.search(r"\b(?:luxury|premium|upscale|high[- ]end)\b", normalized)
                else None
            )
        )
        extraction.property_type = PropertyType.HOTEL.value
    elif has_houseboat:
        req.accommodation = Accommodation.HOUSEBOAT.value
        extraction.property_type = PropertyType.HOUSEBOAT.value
    elif has_resort:
        req.accommodation = (
            Accommodation.LUXURY_RESORT.value
            if re.search(r"\b(?:luxury|premium|upscale|high[- ]end)\b", normalized)
            else None
        )
        extraction.property_type = PropertyType.RESORT.value
    elif has_homestay:
        req.accommodation = Accommodation.HOMESTAY.value
        extraction.property_type = PropertyType.HOMESTAY.value
    elif has_villa:
        req.accommodation = Accommodation.VILLA.value
        extraction.property_type = PropertyType.VILLA.value

    for rating in ratings:
        _append_unique(extraction.tags, f"{rating}-star")

    if has_houseboat:
        _append_unique(req.activities, "Houseboat Stay")

    requested_activities = (
        (r"\bcandle[\s-]?light dinner\b", "Candlelight Dinner"),
        (r"\bscenic views?\b", "Scenic Views"),
    )
    for pattern, activity in requested_activities:
        if re.search(pattern, message, re.IGNORECASE):
            _append_unique(req.activities, activity)

    if re.search(r"\bphotography\s+spots?\b", message, re.IGNORECASE):
        req.activities = [
            activity for activity in req.activities if activity.casefold() != "photography"
        ]
        _append_unique(req.activities, "Photography Spots")
    elif re.search(r"\bphotograph(?:y|ic)\b", message, re.IGNORECASE):
        _append_unique(req.activities, "Photography")

    if re.search(r"\bsightseeing\b", message, re.IGNORECASE):
        _append_unique(req.activities, "Local Sightseeing")

    if re.search(r"\bprivate\s+(?:cab|taxi)\b", message, re.IGNORECASE) and not re.search(
        r"\b(?:sedan|suv|van|tempo|coach)\b",
        message,
        re.IGNORECASE,
    ):
        req.transport = Transport.PRIVATE_CAB.value
    elif re.search(r"\bprivate\s+suv\b", message, re.IGNORECASE):
        req.transport = Transport.PRIVATE_SUV.value
    elif re.search(r"\bprivate\s+tempo\s+traveller\b", message, re.IGNORECASE) and not re.search(
        r"\b\d+\s*[- ]?\s*seater\b",
        message,
        re.IGNORECASE,
    ):
        req.transport = Transport.PRIVATE_TEMPO_TRAVELLER.value
    elif re.search(r"\bairport\s+transfers?\b", message, re.IGNORECASE):
        req.transport = "Airport Transfers"
    elif re.search(r"\bprivate\s+transport(?:ation)?\b", message, re.IGNORECASE):
        req.transport = "Private Transportation"
    elif re.search(
        r"\b(?:local|public)\s+(?:transport(?:ation)?|transit)\b",
        message,
        re.IGNORECASE,
    ):
        req.transport = "Local Transportation"

    # A specific photography request subsumes the generic activity. Keep one
    # canonical entry while retaining the more useful detail.
    if any(activity.casefold() == "couple photography" for activity in req.activities):
        req.activities = [
            activity for activity in req.activities if activity.casefold() != "photography"
        ]

    unique_activities: list[str] = []
    for activity in _canonicalize_activities(req.activities):
        _append_unique(unique_activities, activity)
    req.activities = unique_activities
    _flag_activity_destination_review(extraction)

    room_match = _ROOM_COUNT_PATTERN.search(message)
    if room_match:
        count = room_match.group("count").casefold()
        extraction.rooms = 1 if count == "single" else (
            int(count) if count.isdigit() else _NUMBER_WORDS[count]
        )

    if extraction.duration_days is not None and extraction.duration_days > 0:
        if extraction.duration_nights is None:
            extraction.duration_nights = extraction.duration_days - 1

    special_requests = req.special_requests or ""
    for pattern, detail in (
        (r"\briverside\b|\bby\s+the\s+river\b", "Riverside location"),
        (r"\bconference\s+facilit(?:y|ies)\b|\bmeeting\s+rooms?\b", "Conference facilities"),
        (
            r"\bprofessional\s+(?:group\s+)?tour\s+coordinator\b"
            r"|\bgroup\s+tour\s+coordinator\b|\btrip\s+coordinator\b",
            "Group tour coordinator",
        ),
        (r"\bcustomi[sz]ed\s+activities\b", "Customized activities"),
    ):
        if re.search(pattern, message, re.IGNORECASE):
            special_requests = _append_special_request(special_requests, detail)
    if re.search(r"\b(?:premium|upscale|high[- ]end)\b", message, re.IGNORECASE):
        special_requests = _append_special_request(special_requests, "Premium accommodation")
    for activity_pattern, _ in requested_activities:
        special_requests = re.sub(activity_pattern, "", special_requests, flags=re.IGNORECASE)
    special_requests = re.sub(
        r"\bphotography\s+spots?\b|\bphotograph(?:y|ic)\b",
        "",
        special_requests,
        flags=re.IGNORECASE,
    )
    special_requests = re.sub(r"\s+", " ", special_requests)
    special_requests = re.sub(r"[,;]\s*[,;]+", ", ", special_requests)
    special_requests = re.sub(
        r"^(?:\s*(?:and|or)\s+)+|(?:\s+(?:and|or))\s*(?=[,;]|$)",
        "",
        special_requests,
        flags=re.IGNORECASE,
    )
    special_requests = special_requests.strip(" ,;.")

    if has_houseboat:
        houseboat_context = next(
            (
                sentence
                for sentence in re.split(r"(?<=[.!?;])\s+", message)
                if re.search(r"\bhouse\s*boats?\b", sentence, re.IGNORECASE)
            ),
            "",
        )

        private_houseboat = bool(
            re.search(
                r"\bprivate\s+(?:\w+\s+){0,2}house\s*boats?\b"
                r"|\bhouse\s*boats?\b[^.;!?]{0,40}\bprivate\b",
                houseboat_context,
                re.IGNORECASE,
            )
        )

        one_night_houseboat = bool(
            re.search(
                r"\b(?:one|1)\s+nights?\b[^.;!?]{0,35}\bhouse\s*boats?\b"
                r"|\bhouse\s*boats?\b[^.;!?]{0,35}\b(?:one|1)\s+nights?\b",
                houseboat_context,
                re.IGNORECASE,
            )
        )

        if private_houseboat and one_night_houseboat:
            detail = "Private houseboat stay for one night"
        elif private_houseboat:
            detail = "Private houseboat stay"
        elif one_night_houseboat:
            detail = "Houseboat stay for one night"
        else:
            detail = ""

        if detail:
            special_requests = _append_special_request(special_requests, detail)

    preference_patterns = (
        r"\bpeaceful(?:\s+locations?)?\b",
        r"\bnot\s+too\s+crowded\b",
        r"\bless\s+crowded\b",
        r"\bavoid(?:ing)?\s+crowds?\b",
    )
    for pattern in preference_patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match and not re.search(pattern, special_requests, re.IGNORECASE):
            special_requests = f"{special_requests}; {match.group().strip()}".strip("; ")

    req.special_requests = _normalize_special_requests(special_requests)


def _append_requirement_detail(extraction: EnquiryExtraction, detail: str) -> None:
    current = extraction.requirements.special_requests or ""
    extraction.requirements.special_requests = _normalize_special_requests(
        _append_special_request(current, detail)
    )


def _normalize_categorical_fields(message: str, extraction: EnquiryExtraction) -> None:
    """Keep categorical output within existing options and retain unsupported intent."""
    req = extraction.requirements
    normalized = message.casefold()
    allowed_accommodation = {option.value for option in Accommodation}
    allowed_transport = {option.value for option in Transport}
    allowed_meals = {option.value for option in Meal}
    allowed_activities = {activity.casefold(): activity for activity in KNOWN_ACTIVITIES}
    allowed_property_types = {option.value for option in PropertyType}
    allowed_flags = {option.value for option in EnquiryFlag}

    if req.accommodation not in allowed_accommodation:
        if req.accommodation:
            if "no accommodation" in req.accommodation.casefold():
                _append_requirement_detail(extraction, "No accommodation requested")
            else:
                _append_requirement_detail(
                    extraction,
                    f"Accommodation preference: {req.accommodation}",
                )
        req.accommodation = None

    if req.transport not in allowed_transport:
        if req.transport:
            invalid_transport = req.transport.casefold()
            if "no transport" in invalid_transport:
                _append_requirement_detail(extraction, "No transport requested")
            elif "airport" in invalid_transport:
                _append_requirement_detail(extraction, "Airport transfers requested")
            elif "local" in invalid_transport:
                _append_requirement_detail(extraction, "Local transportation requested")
            elif _shared_coach_transport_requested(message):
                pass
            elif _generic_private_transport_requested(message):
                pass
            elif "private" in invalid_transport and re.search(
                r"\bprivate\s+transport(?:ation)?\b",
                normalized,
            ):
                _append_requirement_detail(extraction, "Private transportation requested")
            else:
                _append_requirement_detail(
                    extraction,
                    f"Transportation preference: {req.transport}",
                )
        req.transport = None

    tempo_match = re.search(r"\btempo\s+travell?er\b", normalized)
    suv_match = re.search(r"\bsuvs?\b", normalized)
    vehicle_alternatives = (
        tempo_match is not None
        and suv_match is not None
        and (
            re.search(
                r"\btempo\s+travell?er\b[^.!?]{0,40}\b(?:or|and)\b"
                r"[^.!?]{0,20}\bsuvs?\b",
                normalized,
            )
            is not None
            or re.search(
                r"\bsuvs?\b[^.!?]{0,40}\b(?:or|and)\b"
                r"[^.!?]{0,20}\btempo\s+travell?er\b",
                normalized,
            )
            is not None
        )
    )
    if vehicle_alternatives and tempo_match is not None and suv_match is not None:
        if tempo_match.start() < suv_match.start():
            req.transport = (
                Transport.TEMPO_TRAVELLER_12.value
                if _tempo_traveller_12_seater_requested(message)
                else Transport.PRIVATE_TEMPO_TRAVELLER.value
            )
        else:
            req.transport = Transport.PRIVATE_SUV.value
        special_requests = req.special_requests or ""
        if not (
            re.search(r"\btempo\s+travell?er\b", special_requests, re.IGNORECASE)
            and re.search(r"\bsuvs?\b", special_requests, re.IGNORECASE)
        ):
            _append_requirement_detail(
                extraction,
                "Transport options requested: Tempo Traveller or SUV",
            )
    elif _tempo_traveller_12_seater_requested(message):
        req.transport = Transport.TEMPO_TRAVELLER_12.value
    elif tempo_match is not None:
        req.transport = Transport.PRIVATE_TEMPO_TRAVELLER.value
    elif suv_match is not None:
        req.transport = Transport.PRIVATE_SUV.value

    if req.transport is None:
        if re.search(r"\bprivate\b[^.;!?]{0,20}\bsuv\b", normalized):
            req.transport = Transport.PRIVATE_SUV.value
        elif re.search(r"\bprivate\s+(?:cab|taxi)\b", normalized):
            req.transport = Transport.PRIVATE_CAB.value
        elif re.search(r"\bprivate\s+sedan\b", normalized):
            req.transport = Transport.PRIVATE_CAB_SEDAN.value
        elif re.search(r"\bluxury\s+sedan\b", normalized):
            req.transport = Transport.LUXURY_SEDAN.value
        elif _tempo_traveller_12_seater_requested(message):
            req.transport = Transport.TEMPO_TRAVELLER_12.value
        elif re.search(r"\bprivate\s+tempo\s+travell?er\b", normalized):
            req.transport = Transport.PRIVATE_TEMPO_TRAVELLER.value
        elif _shared_coach_transport_requested(message):
            req.transport = Transport.SHARED_COACH.value
        elif _generic_private_transport_requested(message):
            req.transport = Transport.PRIVATE_CAB.value

    if (
        req.transport == Transport.SHARED_COACH.value
        and _shared_coach_transport_requested(message)
    ):
        _remove_special_request_details(
            extraction,
            r"(?:transportation preference:\s*)?shared\s+"
            r"(?:transport(?:ation)?|coach|bus|shuttle)"
            r"(?:\s+(?:is\s+)?(?:required|requested))?",
        )

    if req.transport == Transport.PRIVATE_CAB.value and _generic_private_transport_requested(
        message
    ):
        _remove_special_request_details(
            extraction,
            r"(?:transportation preference:\s*)?private\s+transport(?:ation)?"
            r"(?:\s+(?:is\s+)?(?:required|requested))?"
            r"(?:\s+for\s+(?:the\s+)?(?:entire\s+)?trip)?",
        )

    meals: list[str] = []
    for meal in req.meals:
        normalized_meal = meal.strip()
        if normalized_meal in allowed_meals:
            _append_unique(meals, normalized_meal)
        elif normalized_meal and normalized_meal.casefold() not in {
            "no meals required",
            "vegetarian",
            "vegetarian meals",
        }:
            _append_requirement_detail(extraction, f"Meal preference: {normalized_meal}")
    req.meals = meals
    if re.search(r"\bno\s+(?:food|meals?)\b|\bwithout\s+meals?\b", normalized):
        _append_requirement_detail(extraction, "No meals requested")
    elif re.search(r"\b(?:all\s+meals|every\s+meal|full\s+board)\b", normalized):
        _append_unique(meals, Meal.ALL_MEALS.value)
    else:
        for pattern, meal in (
            (r"\bbreakfast\b", Meal.BREAKFAST.value),
            (r"\blunch\b", Meal.LUNCH.value),
            (r"\bdinner\b", Meal.DINNER.value),
        ):
            is_candlelight_dinner = (
                meal == Meal.DINNER.value
                and re.search(r"\bcandle[\s-]?light\s+dinner\b", normalized) is not None
            )
            if re.search(pattern, normalized) and not is_candlelight_dinner:
                _append_unique(meals, meal)
    req.meals = meals

    activities: list[str] = []
    sightseeing_stops: list[str] = []
    for activity in req.activities:
        normalized_activity = activity.strip()
        canonical = allowed_activities.get(normalized_activity.casefold())
        if canonical is None and normalized_activity.casefold().startswith("sightseeing in "):
            canonical = "Local Sightseeing"
            sightseeing_stops.append(normalized_activity[len("Sightseeing in ") :].strip())
        if canonical:
            _append_unique(activities, canonical)
        elif normalized_activity:
            _append_requirement_detail(extraction, f"Requested activity: {normalized_activity}")

    existing_special = (req.special_requests or "").casefold()
    missing_stops = [
        stop
        for stop in sightseeing_stops
        if not re.search(rf"\b{re.escape(stop.casefold())}\b", existing_special)
    ]
    if missing_stops:
        _append_requirement_detail(
            extraction,
            f"Sightseeing in {', '.join(missing_stops)}",
        )

    if re.search(r"\bsightseeing\b|\b(?:visit|explore)\s+[A-Z]", message):
        _append_unique(activities, "Local Sightseeing")
    activity_synonyms = (
        (r"\bshikara\b", "Shikara Ride"),
        (r"\bgulmarg\s+gondola\b", "Gulmarg Gondola"),
        (r"\bhouse\s*boat\s+stay\b", "Houseboat Stay"),
        (r"\bski(?:ing)?\b", "Skiing"),
        (r"\btrek(?:king)?\b", "Trekking"),
        (r"\bparaglid(?:e|ing)\b", "Paragliding"),
        (r"\b(?:river\s+)?raft(?:ing)?\b", "River Rafting"),
        (r"\bcamel\s+safari\b", "Camel Safari"),
        (r"\bscuba\s+div(?:e|ing)\b", "Scuba Diving"),
    )
    for pattern, activity in activity_synonyms:
        if re.search(pattern, normalized):
            _append_unique(activities, activity)
    req.activities = activities

    if (
        req.accommodation
        in {
            Accommodation.LUXURY_RESORT.value,
            Accommodation.FIVE_STAR_HOTEL.value,
        }
        and re.search(r"\b(?:luxury|premium|upscale|high[- ]end)\b", normalized)
    ):
        _remove_special_request_details(
            extraction,
            r"(?:luxury|premium|upscale|high[- ]end)\s+(?:accommodation|resort)"
            r"(?:\s+(?:requested|preferred))?",
        )

    if req.tour_guide is not None and req.tour_guide not in TourGuide:
        req.tour_guide = None
    if extraction.property_type not in allowed_property_types:
        extraction.property_type = None
    extraction.flags = [flag for flag in extraction.flags if flag in allowed_flags]
    allowed_preferences = {
        "Travel for Work",
        "Travel with Pets",
        "Entire Apartment",
        "Couple Friendly",
    }
    extraction.property_preferences = [
        preference
        for preference in extraction.property_preferences
        if preference in allowed_preferences
    ]

    supported_tags = {
        "adventure": r"\badventure\b",
        "business": r"\b(?:business|corporate|company|office|work|team[- ]building)\b",
        "family": r"\bfamily\b|\bfamilies\b",
        "friends": r"\bfriends?\b",
        "honeymoon": r"\bhoneymoon\b",
        "luxury": r"\b(?:luxury|premium|upscale|high[- ]end)\b",
        "peaceful": r"\bpeaceful\b",
        "romantic": r"\bromantic\b",
        "mountain": r"\bmountains?\b",
        "3-star": r"\b3\s*[- ]?\s*star(?:t(?=\s+hotel\b))?\b",
        "4-star": r"\b4\s*[- ]?\s*star(?:t(?=\s+hotel\b))?\b",
        "5-star": r"\b5\s*[- ]?\s*star(?:t(?=\s+hotel\b))?\b",
    }
    extraction.tags = [
        tag
        for tag in extraction.tags
        if tag.casefold() in supported_tags
        and re.search(supported_tags[tag.casefold()], normalized)
    ]


def _canonicalize_activities(activities: list[str]) -> list[str]:
    """Collapse equivalent generic activity labels without losing specificity."""
    canonical: list[str] = []
    for activity in activities:
        normalized = activity.strip()
        if normalized.casefold() in {"sightseeing", "local sightseeing", "city sightseeing"}:
            normalized = "Local Sightseeing"
        canonical.append(normalized)
    return canonical


def _validate_tour_guide_evidence(
    message: str,
    extraction: EnquiryExtraction,
    clarification_fields: list[str] | None = None,
) -> None:
    """Keep only an explicitly supported frontend guide selection."""
    req = extraction.requirements
    normalized = message.casefold()
    if re.search(
        r"\b(?:group\s+)?tour\s+coordinator\b|\btrip\s+coordinator\b",
        normalized,
    ):
        req.tour_guide = None
        return
    mentions_guide = bool(
        re.search(r"\b(?:tour\s+)?guide\b|\bexplore\s+independently\b", normalized)
    )
    explicitly_no_guide = bool(
        re.search(
            r"\b(?:no|without|don't need|do not need|don't want|do not want)\s+"
            r"(?:a\s+)?(?:tour\s+)?guide\b|\bexplore\s+independently\b",
            normalized,
        )
        or re.fullmatch(r"\s*(?:no|no thanks|no, thanks)\s*[.!]?\s*", normalized)
    )
    if explicitly_no_guide:
        req.tour_guide = TourGuide.OPTIONAL
        return
    if (
        clarification_fields is not None
        and FIELD_TOUR_GUIDE in clarification_fields
    ):
        short_answer = normalized.strip(" .!?")
        short_selections = {
            "english": TourGuide.ENGLISH,
            "english speaking": TourGuide.ENGLISH,
            "local": TourGuide.LOCAL_LANGUAGE,
            "local language": TourGuide.LOCAL_LANGUAGE,
            "photography": TourGuide.PHOTOGRAPHY,
            "adventure": TourGuide.ADVENTURE,
            "optional": TourGuide.OPTIONAL,
        }
        if short_answer in short_selections:
            req.tour_guide = short_selections[short_answer]
            return
    if not mentions_guide and not re.fullmatch(r"\s*optional\s*[.!]?\s*", normalized):
        req.tour_guide = None
        return
    if re.search(
        r"\benglish(?:[- ]speaking)?\s+(?:tour\s+)?guide\b"
        r"|\bguide\s+(?:who\s+)?speaks?\s+english\b",
        normalized,
    ):
        req.tour_guide = TourGuide.ENGLISH
    elif re.search(
        r"\blocal(?:[- ]language)?\s+(?:tour\s+)?guide\b"
        r"|\blocal\s+lingu(?:al|istic)\s+guide\b",
        normalized,
    ):
        req.tour_guide = TourGuide.LOCAL_LANGUAGE
    elif re.search(
        r"\b(?:mountain|trekking|hiking|high[- ]altitude|wilderness|expedition)"
        r"\s+(?:tour\s+)?guide\b"
        r"|\b(?:tour\s+)?guide\b[^.!?]{0,40}"
        r"\b(?:mountain|trekking|hiking|high[- ]altitude|wilderness|expedition)\b",
        normalized,
    ):
        req.tour_guide = TourGuide.ADVENTURE
    elif re.search(r"\b(?:photography|photographer)\s+(?:tour\s+)?guide\b", normalized):
        req.tour_guide = TourGuide.PHOTOGRAPHY
    elif re.search(r"\badventure\s+(?:tour\s+)?guide\b", normalized):
        req.tour_guide = TourGuide.ADVENTURE
    elif re.search(
        r"\boptional\s+(?:tour\s+)?guide\b|\bguide\s+is\s+optional\b",
        normalized,
    ) or re.fullmatch(r"\s*optional\s*[.!]?\s*", normalized):
        req.tour_guide = TourGuide.OPTIONAL
    else:
        req.tour_guide = None


def _extract_property_preferences(message: str, extraction: EnquiryExtraction) -> None:
    """Add only explicitly stated optional property preferences."""
    patterns = (
        (r"\b(?:travel(?:ling)?|trip|stay)\s+(?:for\s+)?work\b|\bwork\s+trip\b", "Travel for Work"),
        (r"\b(?:travel(?:ling)?|trip|stay)\s+with\s+(?:(?:my|a)\s+)?pets?\b|\bwith\s+(?:my\s+)?(?:dog|cat|pet)\b|\b(?:pet[- ]?friendly|bring(?:ing)?\s+(?:a\s+)?(?:dog|cat|pet))\b", "Travel with Pets"),
        (r"\b(?:an?\s+)?entire\s+(?:apartment|flat|home)\b", "Entire Apartment"),
        (r"\bcouple[- ]?friendly\b", "Couple Friendly"),
    )
    for pattern, preference in patterns:
        if re.search(pattern, message, re.IGNORECASE):
            _append_unique(extraction.property_preferences, preference)


def _flag_activity_destination_review(extraction: EnquiryExtraction) -> None:
    """Flag only clear geographic mismatches; never discard stated activities."""
    destination = (extraction.destination or "").casefold()
    if not destination or not extraction.requirements.activities:
        return

    activity_regions = {
        "Shikara Ride": ("kashmir", "srinagar"),
        "Gulmarg Gondola": ("kashmir", "gulmarg"),
        "Camel Safari": ("rajasthan", "jaisalmer", "bikaner"),
        "Scuba Diving": ("goa", "andaman", "lakshadweep", "kerala"),
        "Backwater Cruise": ("kerala", "alleppey", "alappuzha", "kumarakom"),
    }
    for activity in extraction.requirements.activities:
        regions = activity_regions.get(activity)
        if regions and not any(region in destination for region in regions):
            _append_unique(extraction.flags, EnquiryFlag.ACTIVITY_DESTINATION_REVIEW.value)
            return


def _apply_explicit_negative_preferences(message: str, extraction: EnquiryExtraction) -> None:
    """Represent an explicit refusal as a completed preference, never null.

    Null/empty means unknown in this API. These canonical values make that
    distinction survive both LLM variation and subsequent conversation merges.
    """
    normalized = message.casefold()
    req = extraction.requirements
    if re.search(r"\b(?:no|without|don't need|do not need)\s+(?:any\s+)?(?:hotel|accommodation|stay)\b", normalized):
        req.accommodation = "No accommodation required"
    if re.search(r"\b(?:no|without|don't need|do not need)\s+(?:any\s+)?(?:transport|transportation|cab|transfer)s?\b", normalized):
        req.transport = "No transport required"
    if re.search(r"\b(?:no|without|don't need|do not need)\s+(?:any\s+)?meals?\b", normalized):
        req.meals = ["No Meals Required"]
    if re.search(r"\b(?:no|without|don't need|do not need)\s+(?:a\s+)?(?:tour\s+)?guide\b", normalized):
        req.tour_guide = TourGuide.OPTIONAL
    if re.search(
        r"\b(?:no|none|without)\s+(?:special\s+)?(?:requests?|requirements?|instructions?)\b"
        r"|\bno\s+special\s+(?:requirements?|instructions?)\b"
        r"|\bno\s+specific\s+(?:requirements?|instructions?)\b"
        r"|\bnothing\s+additional\b"
        r"|\bspecial\s+requests?\b[^.!?]{0,80}\b(?:nothing|none)\b"
        r"|\bnothing\s+(?:from\s+my\s+side|on\s+my\s+side)\b"
        r"[^.!?]{0,80}\bspecial\s+requests?\b",
        normalized,
    ):
        req.special_requests = "No special requests"


def _infer_city_sightseeing(message: str, extraction: EnquiryExtraction) -> None:
    """Turn explicitly named itinerary stops into generic sightseeing only.

    This intentionally does not look up attractions: a named stop supports
    sightseeing in that city, but not a claim that the traveller wants any
    particular monument or experience.
    """
    pattern = re.compile(
        r"\b(?:visit|visiting|explore|exploring|cover|covering)\s+"
        r"(?P<stops>[A-Z][A-Za-z .'-]*(?:\s*,\s*[A-Z][A-Za-z .'-]*)*(?:\s*(?:,?\s+and|\s+& )\s*[A-Z][A-Za-z .'-]*)?)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(message):
        stops = re.split(r"\s*,\s*|\s+(?:and|&)\s+", match.group("stops"))
        for stop in stops:
            # "visit Rajasthan from 15 January" names the overall trip before
            # its dates, not a discrete sightseeing stop.
            if re.search(r"\s+from\b", stop, re.IGNORECASE):
                continue
            # Stop before common sentence continuations such as "with private".
            stop = re.split(r"\s+\b(?:with|for|from|on|in)\b\s+", stop, maxsplit=1)[0]
            stop = stop.strip(" ,.;")
            if stop and re.fullmatch(r"[A-Z][A-Za-z .'-]*", stop):
                _append_unique(extraction.requirements.activities, f"Sightseeing in {stop}")


_MONEY_TOKEN = (
    r"(?:₹\s*)?"
    r"(?P<amount>\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<scale>k|thousand|lakh|lac)?"
)


def _money_value(match: re.Match[str]) -> float:
    amount = float(match.group("amount").replace(",", ""))
    scale = (match.group("scale") or "").casefold()

    if scale in {"k", "thousand"}:
        amount *= 1_000
    elif scale in {"lakh", "lac"}:
        amount *= 100_000

    return amount


def _preserve_vegetarian_meals(message: str, extraction: EnquiryExtraction) -> None:
    if not re.search(r"\bvegetarian\b", message, re.IGNORECASE):
        return

    special_requests = extraction.requirements.special_requests
    if not special_requests:
        extraction.requirements.special_requests = "Vegetarian meals"
    elif "vegetarian" not in special_requests.casefold():
        if special_requests.casefold() in {"no special requests", "no special requirements"}:
            extraction.requirements.special_requests = (
                "Vegetarian meals; no other special requests"
            )
        else:
            extraction.requirements.special_requests = (
                f"{special_requests.rstrip(' .;')}; Vegetarian meals"
            )


def _normalize_trip_type(
    message: str,
    extraction: EnquiryExtraction,
    *,
    preserve_existing: bool = False,
) -> None:
    normalized = message.casefold()
    family_pattern = (
        r"\bfamil(?:y|ies)\s+(?:trip|holiday|vacation|travel|outing|members|of)\b"
        r"|\bwith\s+(?:(?:my|our|the)\s+)?"
        r"(?:famil(?:y|ies)|brothers?|sisters?|siblings?|parents?|mother|father|"
        r"sons?|daughters?|wife|husband|spouse|cousins?|uncles?|aunts?|grandparents?)"
        r"(?![- ]friendly)\b"
    )
    solo_pattern = r"\bsolo\b|\balone\b|\bby\s+myself\b"

    if re.search(family_pattern, normalized):
        extraction.trip_type = TripType.FAMILY.value
        _append_unique(extraction.tags, "family")
    elif _has_group_travel_cue(message) and not re.search(
        solo_pattern,
        normalized,
    ):
        extraction.trip_type = TripType.OTHERS.value
    elif (
        preserve_existing
        and extraction.trip_type
        in {TripType.MYSELF.value, TripType.FAMILY.value, TripType.OTHERS.value}
        and not re.search(solo_pattern, normalized)
    ):
        return
    elif (
        extraction.travelers == 1
        or re.search(solo_pattern, normalized)
        or extraction.trip_type == TripType.MYSELF.value
    ):
        extraction.trip_type = TripType.MYSELF.value
    else:
        extraction.trip_type = TripType.OTHERS.value


def _budget_scope_from_message(message: str, travelers: int | None) -> bool | None:
    budget_mentions = list(re.finditer(r"\bbudget\b", message, re.IGNORECASE))
    contexts = [
        message[max(0, match.start() - 180) : min(len(message), match.end() + 180)]
        for match in budget_mentions
    ] or [message]

    if any(
        re.search(
            r"\bper\s+(?:person|head|travell?er|member)\b"
            r"|\beach(?:\s+(?:person|travell?er|member))?\b",
            context,
            re.IGNORECASE,
        )
        for context in contexts
    ):
        return True
    if travelers == 1 and not (
        _has_group_travel_cue(message)
        and not re.search(r"\b(?:solo|alone|by myself)\b", message, re.IGNORECASE)
    ):
        return True
    if any(
        re.search(
            r"\btotal\b|\bfor\s+both\s+of\s+us\b|\bwhole\s+group\b"
            r"|\bentire\s+group\b|\bfor\s+all\s+of\s+us\b",
            context,
            re.IGNORECASE,
        )
        for context in contexts
    ):
        return False
    if travelers is not None and travelers > 1:
        return False
    return None


def _apply_budget_scope_fallback(message: str, extraction: EnquiryExtraction) -> None:
    if extraction.budget is None:
        return

    is_per_person = _budget_scope_from_message(message, extraction.travelers)
    budget_was_mentioned = re.search(r"\bbudget\b", message, re.IGNORECASE) is not None
    scope_was_stated = re.search(
        r"\bper\s+(?:person|head|travell?er|member)\b"
        r"|\beach(?:\s+(?:person|travell?er|member))?\b"
        r"|\btotal\b|\bwhole\s+group\b|\bentire\s+group\b"
        r"|\bfor\s+both\s+of\s+us\b|\bfor\s+all\s+of\s+us\b",
        message,
        re.IGNORECASE,
    ) is not None
    if is_per_person is not None and (
        budget_was_mentioned
        or scope_was_stated
        or extraction.budget.is_per_person is None
    ):
        extraction.budget.is_per_person = is_per_person
    if is_per_person is None and budget_was_mentioned and extraction.description:
        extraction.description = re.sub(
            r"\b(?:total|group|whole[- ]group|entire[- ]group|per[- ]person|"
            r"per[- ]travell?er)\s+(?=budget\b)",
            "",
            extraction.description,
            flags=re.IGNORECASE,
        )


def _apply_budget_fallback(
    message: str,
    extraction: EnquiryExtraction,
) -> None:
    """Recover an explicit budget when the structured model omitted it.

    Never overwrite an amount already extracted by the model.
    """
    budget_match = re.search(
        r"\bbudget\b[^.;!?]{0,180}",
        message,
        re.IGNORECASE,
    )
    context = budget_match.group() if budget_match is not None else message
    is_per_person = _budget_scope_from_message(message, extraction.travelers)
    if (is_per_person is not None or budget_match is not None) and extraction.budget is not None:
        extraction.budget.is_per_person = is_per_person
    if budget_match is None:
        return

    amounts = list(re.finditer(_MONEY_TOKEN, context, re.IGNORECASE))

    if not amounts:
        return

    currency = None

    if re.search(
        r"\bINR\b|₹|\brupees?\b|\bRs\.?\b",
        context,
        re.IGNORECASE,
    ):
        currency = "INR"
    elif re.search(r"\bGBP\b|£", context, re.IGNORECASE):
        currency = "GBP"
    elif re.search(r"\bUSD\b|\$", context, re.IGNORECASE):
        currency = "USD"
    elif re.search(r"\bEUR\b|€", context, re.IGNORECASE):
        currency = "EUR"

    # Detect ranges without embedding _MONEY_TOKEN into another regex.
    # This avoids duplicate named-group errors if _MONEY_TOKEN defines
    # a named group such as (?P<amount>...).
    range_values = None

    for first, second in zip(amounts, amounts[1:], strict=False):
        connector = context[first.end() : second.start()]

        if re.fullmatch(
            r"\s*(?:and|to|[-–—])\s*",
            connector,
            re.IGNORECASE,
        ):
            range_values = (
                _money_value(first),
                _money_value(second),
            )
            break

    if range_values is not None:
        if extraction.budget_range_min is None or extraction.budget_range_max is None:
            extraction.budget_range_min = min(range_values)
            extraction.budget_range_max = max(range_values)

        if extraction.budget is None:
            extraction.budget = EnquiryBudget(
                currency=currency,
                is_per_person=is_per_person,
            )
        else:
            if extraction.budget.currency is None:
                extraction.budget.currency = currency

            if extraction.budget.is_per_person is None:
                extraction.budget.is_per_person = is_per_person

        return

    # Preserve an amount already extracted by the LLM.
    if extraction.budget is not None and extraction.budget.amount is not None:
        return

    amount = _money_value(amounts[0])

    if extraction.budget is None:
        extraction.budget = EnquiryBudget(
            amount=amount,
            currency=currency,
            is_per_person=is_per_person,
        )
    else:
        extraction.budget.amount = amount
        extraction.budget.currency = extraction.budget.currency or currency

        if extraction.budget.is_per_person is None:
            extraction.budget.is_per_person = is_per_person


def _calculate_per_person_budget(extraction: EnquiryExtraction) -> None:
    budget = extraction.budget
    if budget is None:
        return

    budget.per_person_amount = None
    if (
        budget.amount is None
        or budget.is_per_person is None
        or extraction.travelers is None
        or extraction.travelers < 1
    ):
        return

    amount = Decimal(str(budget.amount))
    if budget.is_per_person:
        budget.per_person_amount = float(amount)
        return

    per_person = (amount / Decimal(extraction.travelers)).quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP,
    )
    budget.per_person_amount = float(per_person)


def _clarification_traveler_count(
    message: str,
    clarification_fields: list[str] | None,
) -> int | None:
    if clarification_fields is None or not {
        FIELD_TRAVELER_NAMES,
        FIELD_TRAVELERS,
    }.intersection(clarification_fields):
        return None

    count_token = rf"(?P<count>{_COUNT_TOKEN_PATTERN})"
    leading_count = re.fullmatch(
        rf"\s*{count_token}\s*(?:[,;:/|–-]\s*.+)?\s*",
        message,
        re.IGNORECASE,
    )
    trailing_count = re.fullmatch(
        rf"\s*.+[,;:/|–-]\s*{count_token}\s*",
        message,
        re.IGNORECASE,
    )
    labeled_patterns = (
        rf"\b(?:in\s+)?total(?:\s*,?\s+the)?\s+"
        rf"(?:(?:number\s+of\s+)?(?:travellers?|travelers?|people)|"
        rf"travel(?:ler|er)?\s+count)(?:\s+count)?\s*(?::|=|is|are)?\s*"
        rf"{count_token}\b",
        rf"\b(?:total(?:\s+(?:headcount|travellers?|travelers?|people))?|headcount)"
        rf"\s*(?::|=|is)?\s*{count_token}\b",
        rf"\b(?:group|party|family)\s+of\s+{count_token}\b",
        rf"\b(?:a\s+)?total\s+of\s+{count_token}\b",
        rf"\b{count_token}\s+(?:travellers?|travelers?|people|persons?|members?|guests?)\b",
        rf"\b(?:we\s+are|there\s+are)\s+{count_token}\s+(?:of\s+us\b)?",
    )
    match = leading_count or trailing_count
    if match is None:
        match = next(
            (
                found
                for pattern in labeled_patterns
                if (found := re.search(pattern, message, re.IGNORECASE)) is not None
            ),
            None,
        )
    if match is None:
        return None

    count = _parse_count(match.group("count"))
    return count if count >= 1 else None


def _remove_non_name_clarification_entries(
    extraction: EnquiryExtraction,
    clarification_fields: list[str] | None,
    message: str,
) -> None:
    if clarification_fields is None or FIELD_TRAVELER_NAMES not in clarification_fields:
        return

    non_names = {"i", "me", "myself", "we", "ourselves"}
    has_headcount = _clarification_traveler_count(message, clarification_fields) is not None
    valid_details: list[TravelerDetail] = []
    for detail in extraction.traveler_details:
        name = detail.name.strip()
        if has_headcount:
            name = re.sub(r"^\d{1,2}\s*[,;:/|–-]\s*", "", name)
            name = re.sub(r"[,;:/|–-]\s*\d{1,2}$", "", name)
        name = re.sub(
            r"^(?:(?:me|myself|i)\s*[,;/]\s*)+",
            "",
            name,
            flags=re.IGNORECASE,
        )
        if (
            name.casefold() in non_names
            or re.fullmatch(
                r"\d{1,3}(?:\s+(?:travellers?|travelers?|people|persons?))?",
                name,
                re.IGNORECASE,
            )
            or (
                has_headcount
                and re.fullmatch(
                    rf"{_COUNT_TOKEN_PATTERN}"
                    r"(?:\s+(?:travellers?|travelers?|people|persons?))?",
                    name,
                    re.IGNORECASE,
                )
            )
        ):
            continue
        detail.name = name
        valid_details.append(detail)
    extraction.traveler_details = valid_details


def _apply_traveler_consistency(
    message: str,
    extraction: EnquiryExtraction,
    *,
    clarification_fields: list[str] | None = None,
) -> None:
    """Reconcile totals and category counts without hiding contradictory evidence."""
    number_pattern = rf"{_COUNT_TOKEN_PATTERN}|a|an"

    def number(value: str) -> int:
        normalized = value.casefold()
        if normalized in {"a", "an"}:
            return 1
        return _parse_count(normalized)

    for detail in extraction.traveler_details:
        if detail.age is not None:
            detail.type = (
                "child"
                if detail.age <= 11
                else "adult"
                if detail.age <= 59
                else "senior"
            )

    adult_match = re.search(
        rf"\b(?P<count>{number_pattern})\s+adults?\b",
        message,
        re.IGNORECASE,
    )
    child_match = re.search(
        rf"\b(?P<count>{number_pattern})\s+(?:children?|kids?)\b",
        message,
        re.IGNORECASE,
    )
    senior_match = re.search(
        rf"\b(?P<count>{number_pattern})\s+"
        r"(?:senior\s+citizens?|seniors?|elderly\s+(?:travellers?|travelers?|people|members))"
        r"\b(?!(?:\s+(?:citizen\s+)?friendly|[- ]friendly))",
        message,
        re.IGNORECASE,
    )
    senior_relation_match = re.search(
        rf"\b(?P<count>{number_pattern})\s+(?:travellers?|travelers?|people|members?)\s+"
        r"(?:is|are)\s+(?:a\s+)?senior(?:\s+citizen)?\b(?![- ]friendly)"
        rf"|\b(?P<included_count>{number_pattern})"
        r"\s+adults?\s*,?\s+including\s+(?:a\s+)?senior(?:\s+citizen)?\b"
        r"(?![- ]friendly)",
        message,
        re.IGNORECASE,
    )
    child_category_mentioned = bool(
        child_match
        or re.search(
            r"\b(?:with|and|including|my|our|the)\s+(?:children?|kids?)\b"
            r"|\b(?:children?|kids?)\s+(?:aged?|ages?|are\s+(?:travelling|traveling|coming|joining))\b",
            message,
            re.IGNORECASE,
        )
    )
    senior_context = re.sub(
        r"\bsenior(?:\s+citizen)?[- ]friendly\b",
        "",
        message,
        flags=re.IGNORECASE,
    )
    senior_category_mentioned = bool(
        senior_match
        or senior_relation_match
        or re.search(
            r"\b(?:with|and|including|my|our|the)\s+"
            r"(?:a\s+|an\s+|one\s+|two\s+|three\s+)?"
            r"(?:senior\s+citizens?|elderly\s+(?:travellers?|travelers?|people|members))\b"
            r"|\b(?:senior\s+citizens?|elderly\s+(?:travellers?|travelers?|people|members))"
            r"\s+(?:are|will\s+be|coming|joining|travelling|traveling)\b",
            senior_context,
            re.IGNORECASE,
        )
    )
    total_match = re.search(
        rf"\b(?:family|group|party|team|company|office\s+team)\s+of\s+"
        rf"(?P<group_count>{number_pattern})\b"
        rf"|\b(?P<plain>{number_pattern})\s+(?:people|travellers?|travelers?|"
        rf"guests?|persons?|employees?|colleagues?|co-workers?|coworkers?|"
        rf"team\s+members?|family\s+members?)\b"
        rf"(?!\s+(?:is|are)\s+(?:a\s+)?senior)"
        rf"|\b(?:we\s+are|there\s+are)\s+(?P<stated>{number_pattern})\s+of\s+us\b"
        rf"|\b(?:a\s+)?total\s+of\s+(?P<total>{number_pattern})\b"
        rf"|\b(?:in\s+)?total(?:\s*,?\s+the)?\s+"
        rf"(?:(?:number\s+of\s+)?(?:travellers?|travelers?|people)|"
        rf"travel(?:ler|er)?\s+count)(?:\s+count)?\s*(?::|=|is|are)?\s*"
        rf"(?P<total_count>{number_pattern})\b",
        message,
        re.IGNORECASE,
    )

    if adult_match:
        extraction.adults = number(adult_match.group("count"))
    elif (
        extraction.travelers is not None
        and len(_valid_traveler_details(extraction)) == extraction.travelers
    ):
        extraction.adults = sum(
            detail.type == "adult" for detail in _valid_traveler_details(extraction)
        )

    explicit_child_count = number(child_match.group("count")) if child_match else None
    ages_match = re.search(
        r"\b(?:children?|kids?)\s+(?:aged?|ages?)\s+"
        r"(?P<ages>\d{1,3}(?:\s*(?:,|and)\s*\d{1,3})*)",
        message,
        re.IGNORECASE,
    )
    stated_ages = (
        [
            int(age)
            for age in re.findall(r"\d{1,3}", ages_match.group("ages"))
            if int(age) <= 120
        ]
        if ages_match
        else []
    )
    age_based_adults = sum(12 <= age <= 59 for age in stated_ages)
    age_based_seniors = sum(age >= 60 for age in stated_ages)
    child_ages = [age for age in stated_ages if age <= 11]
    if explicit_child_count is not None or stated_ages:
        unaged_child_count = max(
            (explicit_child_count or 0) - len(stated_ages),
            0,
        )
        extraction.children = [Child(age=age) for age in child_ages]
        extraction.children.extend(Child(age=None) for _ in range(unaged_child_count))
        if not extraction.traveler_details and stated_ages:
            extraction.adults = (
                number(adult_match.group("count")) + age_based_adults
                if adult_match
                else age_based_adults
            )
    elif child_category_mentioned and not extraction.children:
        extraction.children = []

    if (
        extraction.travelers is not None
        and len(_valid_traveler_details(extraction)) == extraction.travelers
    ):
        details = _valid_traveler_details(extraction)
        if not extraction.children:
            extraction.children = [
                Child(age=None) for detail in details if detail.type == "child"
            ]
        if extraction.seniors is None:
            extraction.seniors = sum(detail.type == "senior" for detail in details)
        if extraction.adults is None and not adult_match:
            extraction.adults = sum(detail.type == "adult" for detail in details)

    if senior_relation_match:
        extraction.seniors = number(
            senior_relation_match.group("count")
            or senior_relation_match.group("included_count")
        ) + age_based_seniors
        if adult_match:
            extraction.adults = max(
                number(adult_match.group("count")) - extraction.seniors,
                0,
            )
    elif senior_match:
        extraction.seniors = number(senior_match.group("count")) + age_based_seniors
    elif age_based_seniors:
        extraction.seniors = age_based_seniors
    elif extraction.seniors is None and not senior_category_mentioned:
        extraction.seniors = 0

    clarification_total = _clarification_traveler_count(message, clarification_fields)
    explicit_total = clarification_total
    if explicit_total is None and total_match:
        explicit_total = number(
            total_match.group("group_count")
            or total_match.group("plain")
            or total_match.group("stated")
            or total_match.group("total")
            or total_match.group("total_count")
        )

    if (
        clarification_fields is not None
        and FIELD_TRAVELER_NAMES in clarification_fields
        and explicit_total is None
        and _valid_traveler_details(extraction)
        and not _has_unquantified_group_members(message)
        and not (
            extraction.travelers is not None
            and extraction.travelers > LARGE_GROUP_TRAVELER_THRESHOLD
        )
    ):
        explicit_total = len(_valid_traveler_details(extraction))
    elif (
        explicit_total is None
        and extraction.travelers is None
        and _valid_traveler_details(extraction)
        and not _has_unquantified_group_members(message)
    ):
        explicit_total = len(_valid_traveler_details(extraction))

    group_count_unknown = (
        explicit_total is None
        and extraction.travelers in {None, 1}
        and _has_group_travel_cue(message)
        and (
            not _valid_traveler_details(extraction)
            or (
                len(_valid_traveler_details(extraction)) == 1
                and _has_unquantified_group_members(message)
            )
        )
        and not re.search(r"\b(?:solo|alone|by myself)\b", message, re.IGNORECASE)
        and adult_match is None
        and explicit_child_count is None
        and not stated_ages
        and not senior_match
        and not senior_relation_match
        and not child_category_mentioned
        and not senior_category_mentioned
    )

    children_known = bool(
        explicit_child_count is not None
        or stated_ages
        or extraction.children
        or not child_category_mentioned
    )
    seniors_known = extraction.seniors is not None or not senior_category_mentioned
    if extraction.seniors is None and seniors_known:
        extraction.seniors = 0

    if explicit_total is not None:
        extraction.travelers = explicit_total
        details = _valid_traveler_details(extraction)
        if (
            len(details) == explicit_total
            and adult_match is None
            and child_match is None
            and senior_match is None
            and senior_relation_match is None
        ):
            extraction.adults = sum(detail.type == "adult" for detail in details)
            extraction.seniors = sum(detail.type == "senior" for detail in details)
            child_count = sum(detail.type == "child" for detail in details)
            extraction.children = extraction.children[:child_count]
            extraction.children.extend(
                Child(age=None)
                for _ in range(child_count - len(extraction.children))
            )

    if (
        clarification_total is not None
        and adult_match is None
        and child_match is None
        and senior_match is None
        and senior_relation_match is None
        and not child_category_mentioned
        and not senior_category_mentioned
    ):
        extraction.seniors = extraction.seniors or 0
        extraction.adults = max(
            clarification_total - len(extraction.children) - extraction.seniors,
            0,
        )

    if extraction.travelers is not None:
        if (
            extraction.adults is None
            and children_known
            and seniors_known
            and (child_category_mentioned or senior_category_mentioned)
        ):
            extraction.adults = max(
                extraction.travelers - len(extraction.children) - (extraction.seniors or 0),
                0,
            )
        elif (
            extraction.adults is None
            and not child_category_mentioned
            and not senior_category_mentioned
            and not extraction.children
        ):
            extraction.adults = extraction.travelers
    elif extraction.adults is not None or extraction.children or (extraction.seniors or 0):
        if children_known and seniors_known:
            if extraction.adults is None:
                extraction.adults = 0
            extraction.travelers = (
                (extraction.adults or 0)
                + len(extraction.children)
                + (extraction.seniors or 0)
            )
    elif _is_first_person_solo_request(message):
        details = _valid_traveler_details(extraction)
        if len(details) <= 1:
            extraction.travelers = 1
            extraction.adults = 1
            extraction.seniors = 0

    composition_known = children_known and seniors_known and extraction.adults is not None
    if composition_known and extraction.travelers is not None:
        composition_total = (
            extraction.adults
            + len(extraction.children)
            + (extraction.seniors or 0)
        )
        if composition_total != extraction.travelers:
            _append_unique(extraction.flags, EnquiryFlag.TRAVELLER_COUNT_REVIEW.value)
            extraction.travelers = composition_total

    if group_count_unknown:
        extraction.travelers = None
        extraction.adults = None
        extraction.children = []
        extraction.seniors = None
    elif (
        clarification_fields is not None
        and FIELD_TRAVELER_NAMES in clarification_fields
        and total_match is None
        and adult_match is None
        and child_match is None
        and senior_match is None
        and senior_relation_match is None
        and _traveler_composition_matches_details(extraction)
    ):
        extraction.flags = [
            flag
            for flag in extraction.flags
            if flag != EnquiryFlag.TRAVELLER_COUNT_REVIEW.value
        ]

    details = _valid_traveler_details(extraction)
    if (
        not group_count_unknown
        and extraction.travelers is not None
        and len(details) == extraction.travelers
        and all(detail.age is not None for detail in details)
    ):
        existing_child_ages = [child.age for child in extraction.children]
        child_details = [detail for detail in details if detail.type == "child"]
        extraction.adults = sum(detail.type == "adult" for detail in details)
        extraction.seniors = sum(detail.type == "senior" for detail in details)
        extraction.children = [
            Child(
                age=(
                    detail.age
                    if detail.age is not None
                    else existing_child_ages[index]
                    if index < len(existing_child_ages)
                    else None
                )
            )
            for index, detail in enumerate(child_details)
        ]


def _is_first_person_solo_request(message: str) -> bool:
    if re.search(r"\b(?:solo|alone|by myself)\b", message, re.IGNORECASE):
        return True

    first_person_trip = re.search(
        r"\bI\s*(?:\([^)]*\)\s*)?(?:"
        r"(?:want|would like|plan|intend|hope|need)\s+to\s+(?:travel|go|visit)\b"
        r"|(?:(?:am\s+)?planning|plan)\b[^.!?]{0,80}\b"
        r"(?:trip|travel|travell?ing|go|visit|holiday|vacation)\b"
        r"|am\s+travell?ing\b)",
        message,
        re.IGNORECASE,
    )
    if first_person_trip is None:
        return False

    group_context = re.search(
        r"\b(?:group|party|family|families|friends|couple|"
        r"two of us|three of us|four of us)\b"
        r"|\bwe\s+(?:are\s+(?:planning|travelling|traveling|going)|"
        r"will\s+(?:travel|go|visit)|(?:plan|intend|hope|want)\s+to\s+"
        r"(?:travel|go|visit))\b"
        r"|\b(?:with|and)\s+(?:my|our|the|a|an)\s+"
        r"(?:brothers?|sisters?|siblings?|parents?|mother|father|sons?|"
        r"daughters?|wife|husband|spouse|friends?|people|travellers?|travelers?)\b"
        r"|\bme\s+and\b",
        message,
        re.IGNORECASE,
    )
    return group_context is None


def _has_group_travel_cue(message: str) -> bool:
    group_terms = (
        r"(?:famil(?:y|ies)|group|party|friends?|couple|others?|"
        r"brothers?|sisters?|siblings?|parents?|mother|father|sons?|"
        r"daughters?|wife|husband|spouse|cousins?|uncles?|aunts?|grandparents?)"
    )
    return bool(
        re.search(
            rf"\b{group_terms}\s+(?:trip|holiday|vacation|travel|outing|tour)\b"
            rf"|\bwith\s+(?:(?:my|our|the)\s+)?{group_terms}(?![- ]friendly)\b"
            r"|\b(?:we|they)\s+(?:are\s+)?"
            r"(?:travelling|traveling|going|visiting)\b"
            r"|\b(?:me|I)(?:\s*\([^)]*\))?\s+and\s+"
            r"(?:(?:my|our|the)\s+)?"
            r"(?:friends?|family|families|group|people|travellers?|travelers?)\b",
            message,
            re.IGNORECASE,
        )
    )


def _has_unquantified_group_members(message: str) -> bool:
    return bool(
        re.search(
            r"\b(?:friends|groups?|parties|teams|colleagues|"
            r"co-workers|coworkers|siblings|cousins|we)\b",
            message,
            re.IGNORECASE,
        )
    )


def _valid_traveler_details(extraction: EnquiryExtraction) -> list[TravelerDetail]:
    """Return each supplied traveller name, including distinct travellers with the same name."""
    return [detail for detail in extraction.traveler_details if detail.name.strip()]


def _expected_traveler_composition(
    extraction: EnquiryExtraction,
) -> tuple[int | None, int | None, int | None]:
    """Return expected adult/child/senior counts when the enquiry states them."""
    total = extraction.travelers
    adults = extraction.adults
    children = len(extraction.children) if extraction.children else None
    seniors = extraction.seniors

    if total is not None:
        if adults is None and children is not None and seniors is not None:
            adults = max(total - children - seniors, 0)
        elif adults is None and children is None and seniors == 0:
            adults = total
        if children is None and adults is not None and seniors is not None:
            children = max(total - adults - seniors, 0)
        if seniors is None and adults is not None and children is not None:
            seniors = max(total - adults - children, 0)

    return adults, children, seniors


def _traveler_composition_matches_details(extraction: EnquiryExtraction) -> bool:
    if extraction.travelers is None:
        return False

    details = _valid_traveler_details(extraction)
    if len(details) != extraction.travelers:
        return False

    expected_adults, expected_children, expected_seniors = _expected_traveler_composition(
        extraction
    )
    actual_counts = (
        sum(detail.type == "adult" for detail in details),
        sum(detail.type == "child" for detail in details),
        sum(detail.type == "senior" for detail in details),
    )
    expected_counts = (expected_adults, expected_children, expected_seniors)
    return all(
        expected is None or actual == expected
        for actual, expected in zip(actual_counts, expected_counts)
    )


def _traveler_names_complete(extraction: EnquiryExtraction) -> bool:
    if EnquiryFlag.TRAVELLER_COUNT_REVIEW.value in extraction.flags:
        return False

    details = _valid_traveler_details(extraction)
    if (
        extraction.travelers is not None
        and extraction.travelers > LARGE_GROUP_TRAVELER_THRESHOLD
    ):
        return bool(details) and _traveler_demographics_complete(details[:1])

    if (
        extraction.trip_type == TripType.FAMILY.value
        and extraction.travelers == 1
        and len(details) == 1
    ):
        return False

    return (
        _traveler_composition_matches_details(extraction)
        and _traveler_demographics_complete(details)
    )


def _traveler_demographics_complete(details: list[TravelerDetail]) -> bool:
    return all(detail.age is not None and detail.gender is not None for detail in details)


def _traveler_demographics_question(details: list[TravelerDetail]) -> str:
    missing: list[str] = []
    for detail in details:
        fields = []
        if detail.age is None:
            fields.append("age")
        if detail.gender is None:
            fields.append("gender")
        if fields:
            missing.append(f"{detail.name} ({' and '.join(fields)})")

    return (
        "Please provide the missing age and gender details for "
        f"{', '.join(missing)}. Gender options are Male, Female, or Other "
        "(including prefer not to say)."
    )


def _count_word(count: int) -> str:
    return {
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
        6: "six",
        7: "seven",
        8: "eight",
        9: "nine",
        10: "ten",
    }.get(count, str(count))


def _traveler_names_question(extraction: EnquiryExtraction | None) -> str:
    if extraction is None:
        return (
            "Please provide the total number of travellers and each traveller's "
            "name, age, and gender (Male, Female, or Other)."
        )

    if EnquiryFlag.TRAVELLER_COUNT_REVIEW.value in extraction.flags:
        if (
            extraction.travelers is not None
            and extraction.travelers > LARGE_GROUP_TRAVELER_THRESHOLD
        ):
            return (
                "The traveller total and category counts do not match. Please confirm "
                "the total number of travellers, the adult, child, and senior counts, "
                "and one group representative's name, age, and gender. No other "
                "traveller profiles are needed."
            )
        return (
            "The traveller total and category counts do not match. Please confirm the "
            "total number of travellers, the adult, child, and senior counts, and each "
            "traveller's name, age, and gender."
        )

    details = _valid_traveler_details(extraction)
    if extraction.travelers is None:
        return (
            "Please confirm the total number of travellers and provide every "
            "traveller's name, age, and gender if the group has "
            f"{LARGE_GROUP_TRAVELER_THRESHOLD} or fewer. For a larger group, provide "
            "one representative's name, age, and gender."
        )
    if extraction.travelers > LARGE_GROUP_TRAVELER_THRESHOLD and not details:
        return (
            "Please provide the name, age, and gender of one group representative; "
            "no other traveller profiles are needed."
        )
    if (
        extraction.travelers > LARGE_GROUP_TRAVELER_THRESHOLD
        and details
        and not _traveler_demographics_complete(details[:1])
    ):
        return _traveler_demographics_question(details[:1])
    if (
        extraction.trip_type == TripType.FAMILY.value
        and extraction.travelers == 1
        and len(details) == 1
    ):
        return (
            f"You mentioned a family trip but only {details[0].name} is named. "
            "Please provide the names, ages, and genders of any additional travellers "
            "and confirm the total number."
        )

    if len(details) > extraction.travelers:
        return (
            f"You provided names for {len(details)} travellers but stated "
            f"{_count_word(extraction.travelers)} travellers. Please confirm each "
            "traveller's name, age, and gender."
        )
    if extraction.travelers == 1 and not details:
        return "Please provide your name, age, and gender (Male, Female, or Other)."

    expected_adults, expected_children, expected_seniors = _expected_traveler_composition(
        extraction
    )
    if len(details) == extraction.travelers and not _traveler_composition_matches_details(
        extraction
    ):
        return (
            "Please confirm each traveller's adult, child, or senior category, age, "
            "and gender (Male, Female, or Other)."
        )
    actual_adults = sum(detail.type == "adult" for detail in details)
    actual_children = sum(detail.type == "child" for detail in details)
    actual_seniors = sum(detail.type == "senior" for detail in details)
    missing_groups: list[tuple[int, str]] = []
    if expected_adults is not None and actual_adults < expected_adults:
        missing_groups.append((expected_adults - actual_adults, "adult"))
    if expected_children is not None and actual_children < expected_children:
        missing_groups.append((expected_children - actual_children, "child"))
    if expected_seniors is not None and actual_seniors < expected_seniors:
        missing_groups.append((expected_seniors - actual_seniors, "senior"))

    if missing_groups:
        descriptions = []
        for count, kind in missing_groups:
            if count == 1:
                descriptions.append(f"the remaining {kind}")
            else:
                plural = {
                    "adult": "adults",
                    "child": "children",
                    "senior": "seniors",
                }[kind]
                descriptions.append(f"the remaining {_count_word(count)} {plural}")
        question = (
            f"Please provide the name, age, and gender for "
            f"{' and '.join(descriptions)}. Gender options are Male, Female, or Other "
            "(including prefer not to say)."
        )
        incomplete_profiles = [
            detail for detail in details if detail.age is None or detail.gender is None
        ]
        if incomplete_profiles:
            question += " " + _traveler_demographics_question(incomplete_profiles)
        return question

    if details and not _traveler_demographics_complete(details):
        return _traveler_demographics_question(details)

    if not _traveler_names_complete(extraction):
        return (
            "Please confirm each traveller's adult, child, or senior category, age, "
            "and gender (Male, Female, or Other)."
        )

    if not details:
        other_travelers = extraction.travelers - 1
        if other_travelers == 1:
            return (
                "Please provide the name, age, and gender of yourself and the other "
                "traveller (Male, Female, or Other)."
            )
        return (
            f"Please provide the names, ages, and genders of yourself and the other "
            f"{_count_word(other_travelers)} travellers (Male, Female, or Other)."
        )

    remaining = max(extraction.travelers - len(details), 0)
    if remaining == 1:
        return "Please provide the remaining traveller's name, age, and gender."
    return (
        f"Please provide the names, ages, and genders of the remaining "
        f"{_count_word(remaining)} travellers. Gender options are Male, Female, "
        "or Other (including prefer not to say)."
    )


def detect_missing_fields(extraction: EnquiryExtraction) -> list[str]:
    """Return every genuinely unanswered required field, then recommendations.

    Explicit accommodation, transport, and meal refusals remain pending until
    the traveller confirms them. A no-guide choice is a valid completed answer,
    while a negative special-requests answer remains pending until confirmed.
    """
    missing: list[str] = []
    req = extraction.requirements

    if not extraction.destination:
        missing.append(FIELD_DESTINATION)

    if not extraction.travel_date:
        missing.append(FIELD_TRAVEL_DATE)

    if not extraction.travel_date_end:
        missing.append(FIELD_TRAVEL_DATE_END)

    if _field_needs_confirmation(FIELD_ACCOMMODATION, req.accommodation):
        missing.append(FIELD_ACCOMMODATION)

    if _field_needs_confirmation(FIELD_TRANSPORT, req.transport):
        missing.append(FIELD_TRANSPORT)

    if _field_needs_confirmation(FIELD_MEALS, req.meals):
        missing.append(FIELD_MEALS)

    if _field_needs_confirmation(FIELD_TOUR_GUIDE, req.tour_guide):
        missing.append(FIELD_TOUR_GUIDE)

    has_preserved_activity = bool(
        req.special_requests
        and re.search(
            r"\brequested activity:|\bcustomi[sz]ed activities\b",
            req.special_requests,
            re.IGNORECASE,
        )
    )
    if not req.activities and not has_preserved_activity:
        missing.append(FIELD_ACTIVITIES)

    if _field_needs_confirmation(FIELD_SPECIAL_INSTRUCTIONS, req.special_requests):
        missing.append(FIELD_SPECIAL_INSTRUCTIONS)

    if not _traveler_names_complete(extraction):
        missing.append(FIELD_TRAVELER_NAMES)

    return missing


def _field_needs_confirmation(field: str, value: object) -> bool:
    """Return true for absent values and explicit refusals awaiting confirmation."""
    if value is None or value == "" or value == []:
        return True
    values = UNCONFIRMED_NEGATIVE_VALUES.get(field, ())
    if isinstance(value, str):
        return value.casefold() in values
    if isinstance(value, list):
        return any(isinstance(item, str) and item.casefold() in values for item in value)
    return False


def generate_clarifying_questions(
    missing: list[str],
    extraction: EnquiryExtraction | None = None,
) -> list[ClarificationQuestion]:
    """Ask missing required fields, followed by budget when it is unknown."""
    missing_set = set(missing)
    required_missing = [field for field in REQUIRED_FIELDS if field in missing_set]
    fields_to_ask = required_missing
    budget_is_unknown = extraction is not None and (
        extraction.budget is None
        or (
            extraction.budget.amount is None
            and extraction.budget_range_min is None
            and extraction.budget_range_max is None
        )
    )
    if FIELD_BUDGET in missing_set or budget_is_unknown:
        fields_to_ask.append(FIELD_BUDGET)

    questions: list[ClarificationQuestion] = []
    for field in fields_to_ask:
        if field == FIELD_TRAVELER_NAMES:
            questions.append(
                ClarificationQuestion(
                    field=field,
                    question=_traveler_names_question(extraction),
                )
            )
            continue
        value = _required_field_value(extraction, field) if extraction else None
        if (
            field == FIELD_TOUR_GUIDE
            and extraction is not None
            and extraction.requirements.special_requests
            and re.search(
                r"\bgroup tour coordinator\b|\btrip coordinator\b",
                extraction.requirements.special_requests,
                re.IGNORECASE,
            )
        ):
            questions.append(
                ClarificationQuestion(
                    field=field,
                    question=(
                        "You requested a group tour coordinator. Do you also need a "
                        "tour guide? If yes, choose English Speaking Guide, Local "
                        "Language Guide, Photography Guide, Adventure Guide, or Optional."
                    ),
                )
            )
            continue
        template = (
            _NEGATIVE_CONFIRMATION_TEMPLATES.get(field)
            if extraction is not None and not _field_is_absent(value)
            else _QUESTION_TEMPLATES.get(field)
        )
        if template is None:
            continue
        questions.append(ClarificationQuestion(field=field, question=template))
        if len(questions) >= MAX_CLARIFYING_QUESTIONS:
            break
    return questions


def _field_is_absent(value: object) -> bool:
    return value is None or value == "" or value == []


def _required_field_value(extraction: EnquiryExtraction | None, field: str) -> object:
    if extraction is None:
        return None
    requirements = extraction.requirements
    values: dict[str, object] = {
        FIELD_ACCOMMODATION: requirements.accommodation,
        FIELD_TRANSPORT: requirements.transport,
        FIELD_MEALS: requirements.meals,
        FIELD_TOUR_GUIDE: requirements.tour_guide,
        FIELD_SPECIAL_INSTRUCTIONS: requirements.special_requests,
    }
    return values.get(field)


def _completeness(missing: list[str]) -> float:
    """Fraction of the ten required fields that are complete."""
    required_missing = sum(1 for f in missing if f in REQUIRED_FIELDS)
    return round(1.0 - (required_missing / len(REQUIRED_FIELDS)), 4)


# LLM interaction


_gateway: LLMGateway | None = None


def _get_gateway() -> LLMGateway:
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway


def _apply_currency_hint(extraction: EnquiryExtraction, currency_hint: str | None) -> None:
    """Fill budget.currency from the customer's profile if the model
    left it null and we have a hint. In-place."""
    if currency_hint and extraction.budget is not None and extraction.budget.currency is None:
        extraction.budget.currency = currency_hint.strip().upper()


def _normalize_clarification_fields(
    clarification_field: str | list[str] | None,
) -> list[str] | None:
    if clarification_field is None:
        return None
    fields = (
        clarification_field.split(",")
        if isinstance(clarification_field, str)
        else clarification_field
    )
    normalized = list(
        dict.fromkeys(field.strip().casefold() for field in fields if field.strip())
    )
    return normalized or None


def _merge_with_previous(
    previous: EnquiryExtraction,
    update: EnquiryExtraction,
    *,
    clarification_fields: list[str] | None = None,
    explicit_traveler_count: bool = False,
) -> EnquiryExtraction:
    """Overlay a follow-up extraction onto the prior enquiry without loss.

    Clarification-field updates are restricted to the addressed field and its
    dependent values. Other follow-ups retain the additive merge behavior.
    """
    merged = previous.model_copy(deep=True)
    clarification_updates = {
        FIELD_DESTINATION: {"destination"},
        FIELD_TRAVEL_DATE: {
            "travel_date",
            "travel_date_end",
            "date_flexibility",
            "duration_days",
            "duration_nights",
        },
        FIELD_TRAVEL_DATE_END: {
            "travel_date",
            "travel_date_end",
            "date_flexibility",
            "duration_days",
            "duration_nights",
        },
        FIELD_TRAVELERS: {
            "travelers",
            "adults",
            "children",
            "seniors",
            "traveler_details",
        },
        FIELD_TRAVELER_NAMES: {
            "travelers",
            "adults",
            "children",
            "seniors",
            "traveler_details",
        },
        FIELD_BUDGET: {"budget", "budget_range_min", "budget_range_max"},
        FIELD_ACCOMMODATION: {"accommodation", "property_type"},
        FIELD_TRANSPORT: {"transport", "special_requests"},
        FIELD_MEALS: {"meals", "special_requests"},
        FIELD_TOUR_GUIDE: {"tour_guide", "special_requests"},
        FIELD_ACTIVITIES: {"activities", "special_requests"},
        FIELD_SPECIAL_INSTRUCTIONS: {"special_requests"},
    }
    allowed_updates = None
    if clarification_fields is not None:
        allowed_updates = set()
        for field in clarification_fields:
            allowed_updates.update(clarification_updates.get(field, set()))

    preserve_previous_traveler_counts = (
        clarification_fields is not None
        and FIELD_TRAVELER_NAMES in clarification_fields
        and FIELD_TRAVELERS not in clarification_fields
        and not explicit_traveler_count
    )

    for field in (
        "title",
        "description",
        "destination",
        "travel_date",
        "travel_date_end",
        "date_flexibility",
        "duration_days",
        "duration_nights",
        "travelers",
        "adults",
        "seniors",
        "budget",
        "budget_range_min",
        "budget_range_max",
        "rooms",
        "property_type",
        "trip_type",
    ):
        if allowed_updates is not None and field not in allowed_updates:
            continue
        if preserve_previous_traveler_counts and field in {
            "travelers",
            "adults",
            "seniors",
        }:
            continue
        value = getattr(update, field)
        if value is not None:
            setattr(merged, field, value)

    for field in ("children", "property_preferences", "flags", "tags"):
        if allowed_updates is not None and field not in allowed_updates:
            continue
        existing = getattr(merged, field)
        for item in getattr(update, field):
            if item not in existing:
                existing.append(item)

    if allowed_updates is None or "traveler_details" in allowed_updates:
        existing_names: dict[str, list[int]] = {}
        for index, detail in enumerate(merged.traveler_details):
            existing_names.setdefault(detail.name.casefold(), []).append(index)
        consumed_names: dict[str, int] = {}
        for detail in update.traveler_details:
            name_key = detail.name.casefold()
            consumed = consumed_names.get(name_key, 0)
            matches = existing_names.get(name_key, [])
            if consumed < len(matches):
                existing_detail = merged.traveler_details[matches[consumed]]
                if detail.type:
                    existing_detail.type = detail.type
                if detail.age is not None:
                    existing_detail.age = detail.age
                if detail.gender is not None:
                    existing_detail.gender = detail.gender
                if not existing_detail.name or detail.name.strip():
                    existing_detail.name = detail.name.strip()
            else:
                existing_names.setdefault(name_key, []).append(len(merged.traveler_details))
                merged.traveler_details.append(detail)
            consumed_names[name_key] = consumed + 1

    for field in (
        "accommodation", "transport", "tour_guide", "special_requests",
    ):
        if allowed_updates is not None and field not in allowed_updates:
            continue
        value = getattr(update.requirements, field)
        if value:
            if (
                field == "special_requests"
                and clarification_fields is not None
                and FIELD_SPECIAL_INSTRUCTIONS not in clarification_fields
            ):
                merged.requirements.special_requests = _append_special_request(
                    merged.requirements.special_requests or "",
                    value,
                )
            else:
                setattr(merged.requirements, field, value)
    for field in ("meals", "activities"):
        if allowed_updates is not None and field not in allowed_updates:
            continue
        existing = getattr(merged.requirements, field)
        updated = getattr(update.requirements, field)
        if clarification_fields is not None and field in clarification_fields:
            setattr(merged.requirements, field, updated.copy())
        else:
            for item in updated:
                _append_unique(existing, item)
    return merged


# Public entry point


def understand(
    message: str,
    *,
    currency_hint: str | None = None,
    previous_extraction: EnquiryExtraction | None = None,
    clarification_field: str | list[str] | None = None,
) -> EnquiryUnderstandResponse:
    """Extract structured enquiry fields from a free-text request.

    Raises AIProviderError / AITimeoutError / AIValidationError. The
    route maps these to HTTP status codes via the app's exception
    handlers.
    """
    gateway = _get_gateway()
    clarification_fields = _normalize_clarification_fields(clarification_field)
    explicit_traveler_count = (
        _clarification_traveler_count(message, clarification_fields) is not None
    )
    prompt = message
    if clarification_fields is not None:
        field_names = ", ".join(clarification_fields)
        prompt = (
            "The following user message answers clarification questions for these "
            f"fields: {field_names}. Extract answers relevant to those fields.\n"
            f"User answer: {message}"
        )
    extraction = gateway.generate_structured_sync(
        prompt=prompt,
        response_model=EnquiryExtraction,
        system=ENQUIRY_SYSTEM_PROMPT.replace(
            "{reference_date}",
            date.today().strftime("%d/%m/%Y"),
        ),
        temperature=0.0,
    ).model_copy(deep=True)

    _remove_non_name_clarification_entries(
        extraction,
        clarification_fields,
        message,
    )
    _apply_date_guard(message, extraction)
    _apply_flexibility_window(message, extraction)
    _apply_traveler_consistency(
        message,
        extraction,
        clarification_fields=clarification_fields,
    )
    _apply_budget_fallback(message, extraction)
    _apply_semantic_preservation(
        message,
        extraction,
        clarification_fields=clarification_fields,
    )
    _apply_currency_hint(extraction, currency_hint)
    if previous_extraction is not None:
        extraction = _merge_with_previous(
            previous_extraction,
            extraction,
            clarification_fields=clarification_fields,
            explicit_traveler_count=explicit_traveler_count,
        )
        _apply_traveler_consistency(
            message,
            extraction,
            clarification_fields=clarification_fields,
        )
        _preserve_extraction_details(extraction)
    _apply_budget_scope_fallback(message, extraction)
    _calculate_per_person_budget(extraction)
    _normalize_trip_type(
        message,
        extraction,
        preserve_existing=previous_extraction is not None and clarification_fields is not None,
    )
    _normalize_categorical_fields(message, extraction)
    _preserve_transport_specifications(message, extraction)
    _preserve_unmapped_activity_details(extraction)

    # Always use a deterministic title instead of trusting inconsistent
    # free-form LLM title generation.
    extraction.title = _build_enquiry_title(extraction)

    missing = detect_missing_fields(extraction)
    questions = generate_clarifying_questions(missing, extraction)
    score = _completeness(missing)

    logger.info(
        "enquiry_understood",
        extra={
            "event": "enquiry_understood",
            "missing_fields": missing,
            "questions_count": len(questions),
            "completeness": score,
            "prompt_version": ENQUIRY_PROMPT_VERSION,
        },
    )

    return EnquiryUnderstandResponse(
        extraction=extraction,
        missing_fields=missing,
        clarifying_questions=questions,
        completeness=score,
        provider="groq",
        prompt_version=ENQUIRY_PROMPT_VERSION,
    )
