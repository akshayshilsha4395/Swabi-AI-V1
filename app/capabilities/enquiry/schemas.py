"""Request, response, and extraction schemas for Enquiry Understanding.

The extraction shape is a superset of:
    * the live Enquiry form (13 fields, source of truth for the UI)
    * the CreateEnquiryDto (NestJS Swagger contract)
    * the Swabi BRD CUST-ENQ-* fields (for future UI additions)

Every field is optional. Missing fields are ``None`` or empty lists,
never fabricated defaults.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.capabilities.enquiry.constants import ASKABLE_FIELDS, TourGuide

logger = logging.getLogger(__name__)

# Sub-objects


class DateFlexibility(BaseModel):
    """Mirrors CreateEnquiryDto.dateFlexibility"""

    is_flexible: bool | None = None
    window_days: int | None = Field(default=None, ge=0, le=30)
    note: str | None = None


class EnquiryBudget(BaseModel):
    """Mirrors the DTO's numeric ``budget`` plus a currency.

    The live form labels budget as per-person; the DTO stores a single
    number. Keep the original amount and expose its deterministic
    per-person equivalent separately.
    """

    amount: float | None = Field(default=None, ge=0)
    currency: str | None = None  # ISO 4217 (e.g. "INR")
    is_per_person: bool | None = None
    per_person_amount: float | None = Field(default=None, ge=0)


class Child(BaseModel):
    """BRD CUST-ENQ-11. UI does not collect this today."""

    age: int | None = Field(default=None, ge=0, le=11)


class TravelerDetail(BaseModel):
    """A traveller's identity and required demographic details."""

    name: str = Field(..., min_length=1)
    type: Literal["adult", "child", "senior"]
    age: int | None = Field(default=None, ge=0, le=120)
    gender: Literal["male", "female", "other"] | None = None

    @field_validator("name")
    @classmethod
    def validate_name_not_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("traveller name must not be blank")
        return normalized

    @field_validator("gender", mode="before")
    @classmethod
    def normalize_gender(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"male", "female", "other"}:
                return normalized
            if normalized in {"prefer not to say", "prefer not to disclose"}:
                return "other"

        logger.warning(
            "Unsupported traveller gender omitted from enquiry extraction",
            extra={"event": "enquiry_traveler_gender_invalid"},
        )
        return None


class EnquiryRequirements(BaseModel):
    """Mirrors CreateEnquiryDto.requirements."""

    accommodation: str | None = None  # DTO: single string
    meals: list[str] = Field(default_factory=list)
    transport: str | None = None  # DTO: single string
    activities: list[str] = Field(default_factory=list)
    tour_guide: TourGuide | None = None  # no DTO slot; frontend maps
    special_requests: str | None = None

    @field_validator("tour_guide", mode="before")
    @classmethod
    def validate_tour_guide(cls, value: object) -> TourGuide | None:
        if value is None or isinstance(value, TourGuide):
            return value
        if isinstance(value, str):
            normalized = value.strip().casefold()
            for guide in TourGuide:
                if normalized == guide.value.casefold():
                    return guide
            if normalized in {"yes", "true"}:
                return None
            if normalized in {"no", "false"}:
                return TourGuide.OPTIONAL

        logger.warning(
            "Unsupported tour guide value omitted from enquiry extraction",
            extra={"event": "enquiry_tour_guide_value_invalid"},
        )
        return None


# Extraction - internal, structured LLM output


class EnquiryExtraction(BaseModel):
    # Identifying
    title: str | None = None  # DTO requires; derive if absent
    description: str | None = None  # UI: Trip Description (min 10)
    destination: str | None = None

    # When
    travel_date: str | None = None  # format: dd/mm/yy
    travel_date_end: str | None = None  # format: dd/mm/yy
    date_flexibility: DateFlexibility | None = None
    duration_days: int | None = Field(default=None, ge=0, le=365)
    duration_nights: int | None = Field(default=None, ge=0, le=365)

    # Who / how many
    travelers: int | None = Field(default=None, ge=1)
    adults: int | None = Field(default=None, ge=0)  # BRD
    children: list[Child] = Field(default_factory=list)  # BRD
    seniors: int | None = Field(default=None, ge=0)
    traveler_details: list[TravelerDetail] = Field(default_factory=list, max_length=50)

    # Money
    budget: EnquiryBudget | None = None
    budget_range_min: float | None = Field(default=None, ge=0)  # DTO
    budget_range_max: float | None = Field(default=None, ge=0)  # DTO

    # Requirements (mapped to the DTO's nested object)
    requirements: EnquiryRequirements = Field(default_factory=EnquiryRequirements)

    # BRD superset (dormant until the UI exposes these fields)
    rooms: int | None = Field(default=None, ge=0, le=50)
    property_type: str | None = None
    property_preferences: list[str] = Field(default_factory=list)
    trip_type: str | None = None
    flags: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


# API - request


class EnquiryExtractRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)

    user_id: str | None = None
    currency_hint: str | None = None
    enquiry_id: str | None = Field(
        default=None,
        min_length=32,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Opaque ID returned for a prior enquiry; send it with clarification answers.",
    )
    clarification_field: str | list[str] | None = Field(
        default=None,
        description=(
            "One or more fields being answered, using field names from "
            "clarifying_questions."
        ),
    )
    # A response extraction from the preceding turn.  It is optional and
    # retained for clients that manage follow-up state themselves.
    previous_extraction: EnquiryExtraction | None = None

    @field_validator("clarification_field", mode="before")
    @classmethod
    def validate_clarification_field(cls, value: object) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            entries = [value]
        elif isinstance(value, list):
            entries = value
        else:
            raise ValueError("clarification_field must be a field name or list of field names")

        fields: list[str] = []
        for entry in entries:
            if not isinstance(entry, str):
                raise ValueError("clarification_field entries must be strings")
            for field in entry.split(","):
                normalized = field.strip().casefold()
                if not normalized:
                    continue
                if normalized not in ASKABLE_FIELDS:
                    raise ValueError(
                        "clarification_field must identify supported enquiry fields"
                    )
                if normalized not in fields:
                    fields.append(normalized)
        if not fields:
            raise ValueError("clarification_field must contain at least one field")
        return fields

    @field_validator("message", mode="before")
    @classmethod
    def validate_message_not_blank(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("message must not be blank")
        return value

    @model_validator(mode="after")
    def validate_follow_up_state(self) -> EnquiryExtractRequest:
        if self.enquiry_id is not None and self.previous_extraction is not None:
            raise ValueError("provide enquiry_id or previous_extraction, not both")
        if self.enquiry_id is not None and not self.clarification_field:
            raise ValueError("clarification_field is required with enquiry_id")
        return self


# API - Response


class ClarificationQuestion(BaseModel):
    field: str
    question: str


class EnquiryUnderstandResponse(BaseModel):
    extraction: EnquiryExtraction
    missing_fields: list[str] = Field(default_factory=list)
    clarifying_questions: list[ClarificationQuestion] = Field(default_factory=list)

    # Required-field coverage, not extraction accuracy: 1.0 means all required
    # fields are present.
    completeness: float = Field(..., ge=0.0, le=1.0)

    # Metadata, same shape as Chat Safety.
    provider: str = ""
    prompt_version: str = ""
    request_id: str = ""
    enquiry_id: str | None = Field(
        default=None,
        description="Opaque ID to reuse for subsequent clarification answers.",
    )
