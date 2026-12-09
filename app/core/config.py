"""Centralized application configuration.

Field names use the lower-case Phase 0 convention. Upper-case properties
are exposed as read-only aliases so guardrail code that reads
``settings.GROQ_API_KEY`` (etc.) continues to work without a rename sweep.

Precedence (highest first):
    init kwargs > environment variables > .env file > field defaults
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "Swabi AI"
    app_env: str = "development"
    app_version: str = "0.1.0"
    service_version: str = "0.2.0"
    debug: bool = True
    log_level: str = "INFO"
    log_format: str = "json"  # "json" | "text"

    # LLM

    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    groq_api_key: str
    groq_chat_url: str = "https://api.groq.com/openai/v1/chat/completions"
    llm_timeout: int = 60
    llm_max_retries: int = 2
    groq_max_concurrent_requests: int = Field(default=1, ge=1)
    groq_tpm_limit: int | None = Field(default=None, ge=1)
    groq_tpm_target_utilization: float = Field(default=0.75, gt=0.0, le=1.0)
    groq_tpm_window_seconds: int = Field(default=60, ge=1)

    llm_temperature: float = 0.0
    llm_max_tokens: int = 512
    llm_consensus_attempts: int = 1  # integration plan 5.2
    llm_fallback_enabled: bool = True

    # LLM Gemini fallback

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: int = 30

    # LLM - circuit breaker

    llm_circuit_failure_threshold: int = 5
    llm_circuit_open_seconds: int = 60

    # Swabi Backend
    swabi_api_base_url: str = ""
    swabi_api_key: str = ""
    swabi_api_timeout: int = 30

    # Redis
    redis_url: str = ""

    # Response caching
    # Disabled until Redis-backed caching has been verified in the target
    # environment.  A cache outage must never block an AI request.
    enable_enquiry_response_cache: bool = False
    enquiry_response_cache_ttl_seconds: int = Field(default=900, ge=1)
    # Must exceed the configured LLM timeout/retry budget so duplicates wait
    # for the in-flight owner instead of issuing a second provider call.
    enquiry_response_cache_lock_ttl_seconds: int = Field(default=210, ge=1)
    enquiry_response_cache_lock_wait_seconds: float = Field(default=210.0, ge=0.0)
    enquiry_session_ttl_seconds: int = Field(default=86400, ge=60)
    enable_support_rag_response_cache: bool = False
    support_rag_response_cache_ttl_seconds: int = Field(default=900, ge=1)
    support_rag_response_cache_lock_ttl_seconds: int = Field(default=210, ge=1)
    support_rag_response_cache_lock_wait_seconds: float = Field(
        default=210.0,
        ge=0.0,
    )

    # Support conversation storage
    support_conversation_ttl_seconds: int = Field(
        default=1800,
        ge=60,
    )
    support_conversation_max_turns: int = Field(default=10, ge=1, le=50)

    # Guardrail service (inbound auth for /api/v1/validate-message)
    guardrail_api_token: str  # required

    # Inbound user authentication
    #
    # In gateway mode NestJS validates the user JWT and attaches a signed,
    # short-lived principal assertion for this private service.  The AI
    # service verifies the assertion but deliberately does not decode the
    # user JWT.  `legacy_service_token` exists only for the staged migration
    # from the historical service-token routes.
    ai_auth_mode: Literal["gateway", "legacy_service_token"] = "gateway"
    ai_gateway_auth_secret: str = ""

    # Feature flags

    enable_rag: bool = True
    enable_tools: bool = False
    enable_evaluation: bool = False

    # Upper-case aliases — for guardrail code (GDv1) that reads
    # settings.GROQ_API_KEY etc. Lower-case field names remain canonical.

    # RAG — embeddings + Qdrant
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "swabi_chunks"
    qdrant_timeout: int = 30

    rag_embedding_model: str = "BAAI/bge-small-en-v1.5"
    rag_embedding_dim: int = 384
    rag_embedding_batch_size: int = 32

    # Rag Retrieval + answer
    rag_top_k: int = 5
    support_max_context_chunks: int = Field(default=5, ge=1)
    support_max_chunk_chars: int = Field(default=1200, ge=1)
    support_answer_max_tokens: int = Field(default=1536, ge=512, le=4096)
    rag_min_score: float = 0.45
    rag_reranker_enabled: bool = False
    rag_reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Swabi backend response encryption (CryptoJS AES)
    # Leave empty if the backend returns plain JSON.
    swabi_response_passphrase: str = ""
    swabi_response_kdf: str = "md5"  # "md5" (CryptoJS default) or "sha256"

    @model_validator(mode="after")
    def _require_gateway_secret(self) -> Settings:
        if self.ai_auth_mode == "gateway" and not self.ai_gateway_auth_secret:
            raise ValueError("AI_GATEWAY_AUTH_SECRET is required when AI_AUTH_MODE=gateway")
        return self

    @property
    def GROQ_API_KEY(self) -> str:
        return self.groq_api_key

    @property
    def GROQ_MODEL(self) -> str:
        return self.llm_model

    @property
    def GROQ_TIMEOUT_SECONDS(self) -> int:
        return self.llm_timeout

    @property
    def LLM_TEMPERATURE(self) -> float:
        return self.llm_temperature

    @property
    def LLM_MAX_TOKENS(self) -> int:
        return self.llm_max_tokens

    @property
    def LLM_CONSENSUS_ATTEMPTS(self) -> int:
        return self.llm_consensus_attempts

    @property
    def LLM_FALLBACK_ENABLED(self) -> bool:
        return self.llm_fallback_enabled

    @property
    def GEMINI_API_KEY(self) -> str:
        return self.gemini_api_key

    @property
    def GEMINI_MODEL(self) -> str:
        return self.gemini_model

    @property
    def GEMINI_TIMEOUT_SECONDS(self) -> int:
        return self.gemini_timeout_seconds

    @property
    def LLM_CIRCUIT_FAILURE_THRESHOLD(self) -> int:
        return self.llm_circuit_failure_threshold

    @property
    def LLM_CIRCUIT_OPEN_SECONDS(self) -> int:
        return self.llm_circuit_open_seconds

    @property
    def GUARDRAIL_API_TOKEN(self) -> str:
        return self.guardrail_api_token

    @property
    def SERVICE_VERSION(self) -> str:
        return self.service_version

    @property
    def LOG_LEVEL(self) -> str:
        return self.log_level

    @property
    def LOG_FORMAT(self) -> str:
        return self.log_format


settings = Settings()
