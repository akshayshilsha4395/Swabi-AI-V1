"""Redis-backed persistence for multi-turn enquiry clarification."""

from __future__ import annotations

import json

from app.capabilities.enquiry.schemas import EnquiryExtraction
from app.core.config import settings
from app.core.logging import get_logger
from app.core.redis import redis_manager

log = get_logger(__name__)


class EnquirySessionUnavailableError(RuntimeError):
    """Raised when enquiry state cannot be read from or written to Redis."""


class EnquirySessionCorruptError(RuntimeError):
    """Raised when stored enquiry state cannot be validated."""


class EnquirySessionStore:
    KEY_PREFIX = "swabi:enquiry:session:v1"

    @classmethod
    def _key(cls, enquiry_id: str) -> str:
        return f"{cls.KEY_PREFIX}:{enquiry_id}"

    async def load(self, enquiry_id: str) -> EnquiryExtraction | None:
        client = redis_manager.client
        if client is None:
            raise EnquirySessionUnavailableError("Redis is not connected")

        try:
            key = self._key(enquiry_id)
            raw = await client.get(key)
            if raw is not None:
                await client.expire(key, settings.enquiry_session_ttl_seconds)
        except Exception as exc:
            log.warning(
                "Enquiry session read failed",
                extra={"event": "enquiry_session_read_failed"},
                exc_info=True,
            )
            raise EnquirySessionUnavailableError from exc

        if raw is None:
            return None

        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("stored enquiry session is not an object")
            return EnquiryExtraction.model_validate(value)
        except (TypeError, ValueError) as exc:
            log.error(
                "Stored enquiry session is invalid",
                extra={"event": "enquiry_session_invalid"},
                exc_info=True,
            )
            raise EnquirySessionCorruptError from exc

    async def save(self, enquiry_id: str, extraction: EnquiryExtraction) -> None:
        client = redis_manager.client
        if client is None:
            raise EnquirySessionUnavailableError("Redis is not connected")

        try:
            await client.set(
                self._key(enquiry_id),
                extraction.model_dump_json(),
                ex=settings.enquiry_session_ttl_seconds,
            )
        except Exception as exc:
            log.warning(
                "Enquiry session write failed",
                extra={"event": "enquiry_session_write_failed"},
                exc_info=True,
            )
            raise EnquirySessionUnavailableError from exc


enquiry_session_store = EnquirySessionStore()
