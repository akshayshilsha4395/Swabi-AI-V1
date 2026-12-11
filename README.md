# Swabi AI

Standalone Python/FastAPI service providing AI capabilities to the Swabi
marketplace. Four capabilities are currently implemented:

- **AI Foundation** (Phase 0) — shared infrastructure for every capability.
- **Chat Safety** — marketplace chat moderation (contact-sharing, off-platform
  transactions, disguised numbers, scattered numbers).
- **Enquiry Understanding** (Phase 1) — free-text travel request → structured
  enquiry fields + clarifying questions.
- **AI Support / RAG** (Phase 2 implementation) — grounded support answers
  from approved knowledge and live Swabi APIs, with audience-aware retrieval,
  policy freshness checks, and hybrid BM25 + dense search.

The service is called **by** the Swabi NestJS backend and, for user-facing
routes, by the frontend through NestJS. AI Support accepts the user's bearer
JWT and forwards it to authorized NestJS endpoints when needed. The service
**never** accesses the Swabi PostgreSQL database.

---

## Architecture

```
Swabi NestJS   = Business source of truth (auth, permissions, transactions)
Python FastAPI = AI service
Groq / Gemini  = Reasoning and generation
LangGraph      = Orchestration (foundation only today)
RAG            = Approved knowledge (dense + BM25, fused with RRF)
Swabi APIs     = Live business data (called by AI Support, never direct DB)
```

### Request flows

**Gateway mode (target production flow for every AI capability):**

```text
Frontend -- user JWT --> NestJS validates identity and scopes
                             |
                             +-- signed principal assertion --> private AI service
                                                                    |
                                             KB answer or delegated live NestJS API read
```

NestJS validates before both KB-only and live Support queries. For a live
request, the AI service forwards the original opaque user JWT to the
allowlisted NestJS API; NestJS authorizes the requested resource.

**Legacy migration flows (temporary only):**

**Service-to-service (Chat Safety, Enquiry Understanding):**

```
NestJS ──(service token + payload)──▶ /api/v1/...
                                         │
                            capability-specific logic
                                         │
                            LLM call through shared gateway
                                         │
       ◀─────────────────────────────────┘
```

**User-facing AI Support:**

```
Frontend ──(user JWT via NestJS)──▶ AI Service /api/v1/support/ask
                                          ├── approved knowledge in Qdrant
                                          └── authorized live calls ──▶ NestJS APIs
```

For a full architecture reference, see
[`docs/architecture.md`](docs/architecture.md).

---

## Routes

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | none | Liveness. Status, uptime, versions. |
| `GET` | `/ready` | none | Readiness. Checks Redis. |
| `GET` | `/metrics` | none | Prometheus text. Counters + circuit state. |
| `POST` | `/api/v1/validate-message` | gateway assertion + `ai:chat-safety` | Chat Safety classification. |
| `POST` | `/api/v1/enquiry/understand` | gateway assertion + `ai:enquiry:understand` | Enquiry Understanding extraction. |
| `POST` | `/api/v1/support/ask` | gateway assertion + `ai:support:ask` | RAG support answer; uses approved knowledge and/or delegated live data. |

`/health`, `/ready`, and `/metrics` are unauthenticated by design — bind
behind a reverse proxy that restricts inbound access.

---

## Chat Safety

### Endpoint

```
POST /api/v1/validate-message
Authorization: Bearer <GUARDRAIL_API_TOKEN>
Content-Type: application/json

{
  "message": "Let's continue on WhatsApp.",
  "message_id": "msg_abc123",        // optional
  "conversation_id": "conv_456",     // optional
  "sender_id": "user_789",           // optional
  "sender_role": "user"              // optional: "user" | "vendor"
}
```

`message` is required and must be 1–4000 characters.

### Response

```json
{
  "allowed": false,
  "action": "BLOCK",
  "category": "OFF_PLATFORM_COMMUNICATION",
  "confidence": 0.96,
  "source": "llm",
  "request_id": "gr_52b80e854eaa49ac",
  "prompt_version": "marketplace_<hash>",
  "provider": "groq"
}
```

| Field | Meaning |
|---|---|
| `allowed` | Whether the marketplace may deliver the message |
| `action` | `ALLOW` or `BLOCK` |
| `category` | Moderation category, or `null` for allow |
| `confidence` | `0.0`–`1.0` |
| `source` | `deterministic`, `llm`, `review`, or `fail_open` |
| `request_id` | Correlates with the `X-Request-ID` response header |
| `prompt_version` | Version hash of the active system prompt |
| `provider` | `groq`, `gemini`, or `""` for deterministic decisions |

The public response contract is locked by
`tests/contract/test_chat_safety_contract.py`.

> **`source="review"`** is emitted when a soft detector (currently the
> scattered-number rule) sees something suspicious but the LLM returns
> ALLOW. The response surfaces this as `allowed=false, action=BLOCK` with
> `source="review"` and lower confidence (0.65).

### Categories

`PHONE_NUMBER`, `EMAIL`, `SOCIAL_CONTACT`, `EXTERNAL_URL`,
`PAYMENT_INFORMATION`, `OFF_PLATFORM_COMMUNICATION`,
`OFF_PLATFORM_TRANSACTION`, `OTHER_PROHIBITED_CONTENT`.

### Detection layers

1. **Hard deterministic** — phone, email, URL, UPI, disguised number runs,
   arithmetic encoding, high digit density. A match returns BLOCK
   immediately; the LLM is skipped.
2. **Soft deterministic** — scattered-number detection. Returns
   BLOCK / REVIEW / ALLOW based on aggregate chain analysis. A REVIEW
   signal escalates even when the LLM says ALLOW.
3. **LLM classifier** — Groq with Gemini fallback. Handles contextual intent,
   obfuscated contact sharing, and mixed-language messages (English, Hindi,
   Hinglish, Devanagari).
4. **Policy layer** — maps evidence to a final decision.

### Failure policy

When all LLM providers are unavailable (or all provider circuits are open),
the service **fails open**, unless a soft detector already flagged REVIEW:

- No REVIEW signal: `allowed=true, action=ALLOW, confidence=0.0,
  source="fail_open"`
- REVIEW signal present: `allowed=false, action=BLOCK, source="review"`

> **Production release gate.** The fail-open policy for the no-signal case
> is a deliberate product decision. It must be approved in writing by the
> Swabi product/backend owner before production traffic.

### Circuit breaker

Per-provider. Opens after `LLM_CIRCUIT_FAILURE_THRESHOLD` consecutive
failures. Half-open probe after `LLM_CIRCUIT_OPEN_SECONDS`. State is
exposed via `/metrics`.

### Connection pooling

`GroqProvider.generate_sync()` uses a module-level shared `httpx.Client`
with `max_keepalive_connections=20`, `max_connections=50`, and
`keepalive_expiry=30s`. The client is created lazily on first use and
closed on FastAPI shutdown (and again via `atexit` as a safety net).

---

## Enquiry Understanding

### Endpoint

```
POST /api/v1/enquiry/understand
Authorization: Bearer <user JWT>
X-Swabi-Principal: <base64url-encoded signed principal>
X-Swabi-Principal-Signature: <hex HMAC-SHA-256 signature>
Content-Type: application/json

{
  "message": "We want to visit Rajasthan from 15 January to 21 January 2027. There are 3 adults. Our budget is approximately 90,000 INR total. We want to visit Jaipur, Jodhpur and Udaipur with private transportation.",
  "user_id": "u_123",           // optional, reserved for personalization
  "currency_hint": "INR",       // optional, from customer profile
  "enquiry_id": null,           // returned by a prior response for short follow-ups
  "clarification_field": null,   // optional field key from clarifying_questions
  "previous_extraction": null    // legacy client-managed follow-up state
}
```

In production gateway mode, NestJS sends the user JWT and signed principal
headers shown above. See
[`docs/auth_gateway_contract.md`](docs/auth_gateway_contract.md) for signing,
scope, and deployment requirements. `GUARDRAIL_API_TOKEN` is accepted only
when `AI_AUTH_MODE=legacy_service_token` during migration.

`message` is required and must be 1–4000 characters. When using server-managed
follow-ups, `clarification_field` is required with `enquiry_id`, and
`previous_extraction` must not be sent in the same request. See the follow-up
flow below for payload examples and the client-managed alternative.

### Response

```json
{
  "extraction": {
    "title": "7-Day trip to Rajasthan",
    "description": "Wants to visit Rajasthan, specifically Jaipur, Jodhpur and Udaipur, from 15/01/27 to 21/01/27, with 3 adults, total budget of 90,000 INR, and private transportation",
    "destination": "Rajasthan",
    "travel_date": "15/01/27",
    "travel_date_end": "21/01/27",
    "date_flexibility": null,
    "duration_days": 7,
    "duration_nights": 6,
    "travelers": 3,
    "adults": 3,
    "children": [],
    "seniors": 0,
    "traveler_details": [],
    "budget": {
      "amount": 90000.0,
      "currency": "INR",
      "is_per_person": false,
      "per_person_amount": 30000.0
    },
    "budget_range_min": null,
    "budget_range_max": null,
    "requirements": {
      "accommodation": null,
      "meals": [],
      "transport": "Private Cab",
      "activities": ["Local Sightseeing"],
      "tour_guide": null,
      "special_requests": "Sightseeing in Jaipur, Jodhpur and Udaipur"
    },
    "rooms": null,
    "property_type": null,
    "property_preferences": [],
    "trip_type": "others",
    "flags": [],
    "tags": []
  },
  "missing_fields": ["accommodation", "meals", "tour_guide", "traveler_names"],
  "clarifying_questions": [
    {"field": "accommodation", "question": "Please choose an accommodation option: 3-Star Hotel, 4-Star Hotel, 5-Star Hotel, Luxury Resort, Houseboat, Homestay, or Villa."},
    {"field": "meals", "question": "Which meal option would you prefer: Breakfast, Lunch, Dinner, or All Meals?"},
    {"field": "tour_guide", "question": "Which type of tour guide would you prefer: English Speaking Guide, Local Language Guide, Photography Guide, Adventure Guide, or Optional?"},
    {"field": "traveler_names", "question": "Please provide each traveller's name, age, and gender (Male, Female, or Other)."}
  ],
  "completeness": 0.6,
  "provider": "groq",
  "prompt_version": "enquiry_<hash>",
  "request_id": "gr_...",
  "enquiry_id": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
}
```

The public response contract is locked by
`tests/contract/test_enquiry_contract.py`.

### Required-answer detection and follow-ups

Completeness is calculated from ten required answers: destination, travel start
date, travel end date, accommodation, transport, meals, tour guide, activities,
special requests, and complete traveller profiles (name, age, and gender). For
groups larger than 8, one representative's complete profile is required; groups
of 8 or fewer require a profile for every traveller. It is
`completed_required_fields / 10`, rounded to four decimal places. Budget,
traveller count, duration, rooms, and flexibility do not affect this score.

An unprovided budget is asked as an optional follow-up after required-field
questions. It is not added to `missing_fields` and does not affect completeness.
Explicit answers such as "No special requests", "No special requirements",
"Nothing additional", and "nothing from my side" are complete. A dietary
preference with no meal timing still requires a meal choice, and an answer
combining a dietary preference with "no other special requests" may require
confirmation.

Unsupported negative or preference wording is preserved in `special_requests`
without creating categorical values. A no-guide preference maps to the
existing `Optional` choice; meal timing still needs a supported meal option.
An explicitly named itinerary maps to the existing `Local Sightseeing`
activity, while the named stops remain in free text or the description.

#### Sending clarification answers

The initial request contains the full trip description in `message`. If
clarifications are needed, the response returns an `enquiry_id` and
`clarifying_questions`. For a server-managed follow-up, **do not resend the
original description, the previous extraction, or the question text**. Send
the traveller's answer in `message`, the same `enquiry_id`, and the exact
`field` value from each question being answered in `clarification_field`.
`request_id` is only for tracing one HTTP request; it is not the session ID.

For example, if the response includes:

```json
{"field": "traveler_names", "question": "Please provide each traveller's name, age, and gender (Male, Female, or Other)."}
```

and the user answers “Rahul (adult, 34, male), Priya (adult, 32, female), and
Aarav (child, 8, male)”, send:

```json
{
  "message": "Rahul (adult, 34, male), Priya (adult, 32, female), Aarav (child, 8, male)",
  "enquiry_id": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  "clarification_field": "traveler_names"
}
```

`clarification_field` may be one field name, a comma-separated string, or a
list of field names. Use the `field` values from `clarifying_questions`, not
the human-readable question. Supported names include `destination`,
`travel_date`, `travel_date_end`, `accommodation`, `transport`, `meals`,
`tour_guide`, `activities`, `special_requests`, `traveler_names`, `budget`,
and `travelers`. To answer several questions in one turn, combine the answers
in `message` and identify each field, for example:

```json
{
  "message": "25 travellers; breakfast and dinner; private SUV",
  "enquiry_id": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  "clarification_field": ["traveler_names", "meals", "transport"]
}
```

The response contains the updated extraction and the same `enquiry_id`; use
that ID for the next clarification turn. Re-answering `meals` or `activities`
replaces that field. Traveller-count changes recalculate the existing
budget's per-person amount without changing an explicit per-person/total
budget scope.

If the initial response has `enquiry_id: null` because Redis is unavailable,
or a client manages state itself, send the answer in `message` and the prior
response's `extraction` object as `previous_extraction`. Do not send
`enquiry_id` and `previous_extraction` together. The original description is
not needed in this mode either because `previous_extraction` carries the
previously extracted trip state.

The `enquiry_id` expires after 24 hours of inactivity by default
(`ENQUIRY_SESSION_TTL_SECONDS`). Redis must be available for server-managed
follow-ups. Responses from different sessions and clarification fields are
isolated in the response cache.

For groups larger than 8, the total still includes every traveller, but only
one representative's name, age, and gender are required; groups of 8 or fewer
require every traveller's name, age, and gender. Gender values are `male`,
`female`, or `other`; “Prefer not to say” is normalized to `other`. Age is an
integer from 0 to 120, and age and gender are not inferred. If the count is
unknown, provide the profiles to infer it when there are no unnamed companions,
or answer with a count such as `25` or `25, Harsh`. Number words and natural
phrasings such as “thirty-five travellers” or “the total traveller count is
thirty” are also understood.
`me` and `myself` are not names, and a count-only answer retains an already
recorded representative; if none is recorded, the service asks for a complete
representative profile.

When answering a tour-guide question, short choices such as “local”,
“photography”, or “optional” map to the corresponding supported guide option.
Traveller totals have no 50-person schema ceiling, and the per-person budget
uses the full total.

### Redis response cache

Enquiry Understanding optionally caches successful, validated responses in
Redis. Enable it with `ENABLE_ENQUIRY_RESPONSE_CACHE=true`.

- A key hashes normalized message text, `currency_hint`, `previous_extraction`,
  `enquiry_id`, `clarification_field`, model, prompt version, and
  response-schema version. Raw messages are never used as Redis keys.
- Cache entries expire after `ENQUIRY_RESPONSE_CACHE_TTL_SECONDS` (default:
  900 seconds). Each response receives the current HTTP request ID; request
  IDs are not stored in cached payloads.
- On a cache miss, Redis single-flight locking lets one request call the LLM.
  Identical concurrent requests wait for its cached result instead of starting
  duplicate LLM work. Lock cleanup checks its ownership token before deleting
  the lock, so one request cannot release another request's lock.
- Redis read, write, or lock failures fail open: enquiry processing continues
  without caching. `/ready` reports degraded while Redis is unavailable.

Verified behavior includes Redis cache hits, fresh request IDs on cached
responses, TTL expiration, single-flight protection for concurrent identical
requests, safe lock cleanup, fail-open behavior during a Redis outage, and
recovery after Redis restarts.

### Static Support RAG response cache

`POST /api/v1/support/ask` can optionally cache successful knowledge-base
answers when `ENABLE_SUPPORT_RAG_RESPONSE_CACHE=true`. It is disabled by
default. The request must be confidently classified as static RAG, have no
conversation context or user-specific request fields, pass knowledge-version
authority checks, and produce an answered response with verified citations.

- The key hashes the normalized question, audience, knowledge area and index
  version, source-planner and answer-prompt versions, configured model/provider,
  response-schema version, and retrieval settings. It does not depend on
  planner-generated query wording, which may vary for an identical request.
- Cache hits still run source planning and current knowledge-version
  validation first. This prevents a cached static answer from bypassing the
  live-data decision or serving an obsolete knowledge index.
- Mixed-source, live-data, public-catalogue, conversational, insufficient-
  context, and unverified responses are not cached. In particular, bookings,
  bids, payments, packages, and other changing backend data remain live.
- Entries expire after `SUPPORT_RAG_RESPONSE_CACHE_TTL_SECONDS` (default:
  900 seconds). Cached responses receive the current request ID.
- Single-flight locks reduce duplicate answer-generation work. Redis failures
  fail open and the normal support path continues.

Targeted validation passed on 19 Nov 2026:
`python -m pytest tests/integration/support/test_response_cache.py tests/integration/support/test_api.py tests/unit/support/test_service.py -q`
(33 passed).

### Extraction fields

Every field is optional. Missing fields are `null` (scalars) or `[]`
(lists). No fabricated defaults.

The extraction schema is a **superset** of three sources:

- the live Enquiry form (13 fields)
- the `CreateEnquiryDto` (NestJS Swagger contract)
- the Swabi BRD `CUST-ENQ-*` fields (for future UI additions)

Fields the UI does not currently render (`rooms`, `property_type`,
`trip_type`, `flags`, `adults`, `children[]`, `seniors`) are populated when the
user mentions them and are dormant otherwise.

### Date resolution rules

- **Month-only** expressions (`"in December"`) leave `travel_date` null.
  The frontend's date picker collects the actual date.
- **Explicit dates** (`"15/12/26"`) are returned as `dd/mm/yy`.
- **Ordinal weekdays** (`"first Saturday of December"`, `"next Monday"`)
  are resolved using the current date as reference.
- `travel_date_end` is extracted only when the user explicitly provides
  an end date or a resolvable date range.
- Duration alone never generates an end date.
- When an explicit start/end range is present and duration is absent,
  duration can be derived from that range.
- Broad periods such as "late December" remain in
  `date_flexibility.note`.
  
### Canonical activities

The ten existing activity options are the only values returned in the
categorical `activities` field:

```
Shikara Ride, Gulmarg Gondola, Houseboat Stay, Skiing, Trekking,
Paragliding, Local Sightseeing, River Rafting, Camel Safari, Scuba Diving
```

Other requested experiences are preserved in `special_requests`; they are not
returned as invented activity options. When a supported activity list is
present in the description, unsupported items are retained in
`special_requests` rather than left only in the summary.

### Enum values

- **`accommodation`** (single string): `3-Star Hotel`, `4-Star Hotel`,
  `5-Star Hotel`, `Luxury Resort`, `Houseboat`, `Homestay`, `Villa`
  An unrated hotel explicitly described as luxury/premium maps to `5-Star
  Hotel`; this mapping does not apply to other stay types. A combined luxury
  hotels-and-resorts request maps to `Luxury Resort`; `property_type` retains
  `hotel+resort`. An unrated hotel paired with exactly one homestay, houseboat,
  or villa uses that explicitly named option. A luxury/premium beach resort
  maps to `Luxury Resort`; a villa mentioned as a separate pool or room
  preference remains in `special_requests` and does not replace the resort.
- **`transport`** (single string): `Private Cab`, `Private Cab (Sedan)`,
  `Private Tempo Traveller`, `Private SUV`, `Tempo Traveller (12-Seater)`,
  `Luxury Sedan`, `Shared Coach`. Generic private transportation maps to
  `Private Cab` and generic shared transportation to `Shared Coach`; explicit
  vehicle and seating details take precedence when stated. Drivetrain details
  such as 4x4 are preserved in `special_requests`. When multiple vehicle
  alternatives are requested, the first supported option is used in this
  single-valued field and the alternative phrase is retained once in
  `special_requests`.
- **`meals`** (list): `Breakfast`, `Lunch`, `Dinner`, `All Meals`
- **`tour_guide`** (single string): `English Speaking Guide`,
  `Local Language Guide`, `Photography Guide`, `Adventure Guide`, `Optional`.
  A guide type or language is emitted only when the traveller states it. A
  group tour coordinator is kept as a special request; if no guide type is
  stated, the service asks whether a separate guide is also needed.
- **`property_type`** (single string, BRD field): `villa`, `apartment`,
  `hotel`, `homestay`, `resort`, `houseboat`, `resort+houseboat`,
  `hotel+resort`, `hotel+resort+houseboat`, `guesthouse`, `other`
- **`property_preferences`** (optional list): `Travel for Work`, `Travel with
  Pets`, `Entire Apartment`, `Couple Friendly`. These are populated only from
  explicit user wording and never affect missing fields or completeness.
- **`trip_type`** (single string, BRD field): `myself`, `family`, `others`.
  Corporate, friends, honeymoon, romantic, and adventure travel map to
  `others`; the existing enum values remain unchanged.
- **`flags`** (list, BRD field): `work`, `pets`, `couple_friendly`,
  `entire_apartment`, `activity_destination_review`,
  `traveller_count_review`

### Missing-field detection

Missing fields are calculated deterministically.

The ten required fields are `destination`, `travel_date`,
`travel_date_end`, `accommodation`, `transport`, `meals`, `tour_guide`,
`activities`, `special_requests`, and `traveler_names`. The last field is
complete only when the required traveller profile(s) include name, age, and
gender. Every missing required field receives one clarifying question. An
additional budget question is asked after required fields when no budget amount
or range is available, but budget remains optional extraction data and is not
included in `missing_fields` or the completeness score. Travellers, duration,
rooms, flexibility, and description also remain optional extraction data.

`completeness` measures required-field coverage, not extraction accuracy. It
is `completed_required_fields / 10`; a value of `1.0` means all ten required
answers are present.

Traveller totals are reconciled from explicit group, adult, child, and senior
counts. When no child or senior category is stated, identified travellers are
classified as adults. `traveler_details` contains `name`, `type`, `age`, and
`gender`; age and gender are required for completeness and are never invented.
Gender is normalized to `male`, `female`, or `other`, with “Prefer not to say”
mapped to `other`. Child ages in the separate `children` summary remain null
when unstated. Conflicting totals are flagged for confirmation with
`traveller_count_review`.

The representative-only rule applies when `travelers > 8`; exactly 8 still
requires every traveller's complete profile. For an unnumbered group with
unnamed companions (for example, “me (Harsh) and my friends”), the named person
is not assumed to be the whole party. Clarification replies treat a bare or
leading number as the total, not as a name; `me`/`myself` are not traveller
names. Explicit headcounts, including totals above 50, are accepted, including
number-word forms and natural-language total-count phrasing. A total budget's
per-person amount is recalculated using the full headcount.

Potentially incompatible activity/destination pairs are retained exactly as
requested and marked with `activity_destination_review` for downstream review.

### Scope

The service does not create business enquiries or write to the business
database. It may temporarily persist extraction state in Redis for clarification
follow-ups. It does **not**:

- create an enquiry
- call vendors or bids
- touch bookings, payments, or escrow
- write anything to the database

It is a text → structured JSON transform with optional, expiring follow-up state.

---

## AI Support (Phase 2)

### Endpoint and authentication

```
POST /api/v1/support/ask
Authorization: Bearer <user JWT>
Content-Type: application/json

{
  "question": "How can I book a package through an enquiry?",
  "audience": "customer"
}
```

### Server-managed multi-turn conversations

In gateway mode, Support conversation history is owned by the service, not by
the browser. The first request omits `conversation_id`; the response returns a
new ID. Every follow-up sends that ID with the same authenticated user and
audience:

```json
{
  "question": "Show my payment history",
  "audience": "customer"
}
```

```json
{
  "conversation_id": "fe3dca3d-7a85-4475-9348-f1a273858ab8",
  "answer": "You have 20 payments: 17 completed and 3 pending..."
}
```

```json
{
  "question": "Only show the latest two",
  "audience": "customer",
  "conversation_id": "fe3dca3d-7a85-4475-9348-f1a273858ab8"
}
```

The AI service derives the conversation owner from the verified gateway
principal, hashes that ID, and stores a Redis list scoped by user, audience,
and conversation ID. It loads bounded recent turns before planning and answer
generation, then atomically appends the completed user/assistant exchange,
trims old messages, and refreshes the inactivity TTL. The raw user ID and JWT
are never written to Redis.

Do not send `conversation_history` from browser clients in gateway mode; it is
ignored for a new server-managed conversation and replaced with Redis history
for a follow-up. The field remains only as temporary compatibility input in
`legacy_service_token` mode, which cannot establish a trusted user owner and
therefore does not persist multi-turn history.

The integration must bind the audience and JWT to the authenticated session
and enforce role scope server-side; a client-supplied audience is not an
authorization grant. History helps resolve references and constraints but
never grants access or changes role scope.

The route requires a user bearer token. Private live-data calls forward that
token to NestJS, where authorization remains authoritative. Public catalogue
intents (packages, package details, activities, and popular destinations) do
not require a JWT at the Swabi API call. The AI service never queries the
Swabi database directly.

### Answer sources

- **Approved knowledge:** Stable policies and process guidance are retrieved
  from Qdrant, filtered by audience and knowledge area. Policy chunks must be
  approved, effective, and not expired.
- **Hybrid intent and answers:** A structured source planner runs for each
  support question and independently identifies a supported live-data intent
  and any knowledge-base subquestion. Deterministic checks still enforce
  audience scope; authorized facts are fetched from NestJS and combined with
  approved RAG evidence when both are needed. The answer LLM receives only
  allowlisted live fields and retrieved knowledge.
- **Conversation context and limits:** Gateway-mode requests use up to 10
  recent server-managed Redis turns (`user` or `assistant`, at most 2,000
  characters each). Explicit list limits are applied before answer generation;
  over-limit generated lists fall back to the exact trimmed live results.
  Broad payment-history requests summarize up to 20 available records and
  offer a follow-up; other unspecified lists default to five records.
  Live-only requests skip Qdrant and knowledge-version checks.
- **Latency and retries:** Every support question uses the structured source
  planner so mixed-source requests do not depend on phrase-matching gates.
  Live NestJS requests use an 8-second per-attempt timeout, with up to 3
  attempts and bounded retry delays.

- **No unsupported claims:** The current package endpoint filters only by
  destination. It does not expose season, travel-date availability, budget,
  or group-size filters; the answer says these constraints could not be
  checked and does not claim matching availability.
- **Grounding:** RAG answers cite retrieved chunks. Live-only answers have no
  knowledge citations and identify their source through `live_data_sources`.
  Unsupported or out-of-scope questions receive a safe fallback with
  audience-specific app guidance.

### Combined Live Data + RAG responses

AI Support supports three source-routing modes:

| Request type | Live NestJS API | RAG / Qdrant | Answer behavior |
|---|---|---|---|
| Knowledge-only | No | Yes | Generates an answer grounded in approved knowledge with citations. |
| Live-data-only | Yes | No | Generates an answer using authorized, allowlisted live data. |
| Mixed-source | Yes | Yes | Combines authorized live data and approved knowledge in one response. |

For every question, the structured source planner independently identifies
the supported live-data intent and whether approved knowledge is also needed.
It can return a focused knowledge query so mixed questions retrieve the
relevant policy or workflow rather than relying on the full mixed message.
The service then:

1. Plans the live-data and knowledge requirements independently.
2. Fetches the requested personal or marketplace data from the appropriate
   NestJS endpoint using the original user JWT.
3. Retrieves approved knowledge using the planner's knowledge query when
   required.
4. Passes the allowlisted live facts, retrieved knowledge, and relevant
   conversation context to answer generation.
5. Returns one combined answer with knowledge citations and live-data
   source metadata.

For example:

**Question:**
"Show my upcoming bookings and explain the cancellation policy."

Expected behavior:
- Fetch the customer's upcoming bookings through `GET /api/bookings/my`.
- Retrieve the applicable cancellation policy from the knowledge base.
- Generate one answer containing the booking information and policy explanation.
- Include citations for the knowledge-based policy information.

A personal-data request must not be discarded merely because the same
question also contains policy or process keywords.

### Support response metadata

| Field | Meaning |
|---|---|
| `answer_type` | Result category, such as `answered` or `needs_live_data`. |
| `citations` | Retrieved knowledge chunks supporting the answer. |
| `retrieval_mode_used` | Retrieval mode, including `hybrid_live` for combined live and knowledge retrieval. |
| `knowledge_version` | Active knowledge version used for retrieval. |
| `live_data_used` | Whether live NestJS data was successfully used. |
| `live_data_sources` | NestJS endpoint labels used for live retrieval. |
| `live_data_warning` | Warning when live-data retrieval has an issue. |
| `confidence` | Answer confidence score. |
| `request_id` | Request correlation identifier. |

Live-only requests do not require knowledge citations. Mixed-source
responses should cite retrieved knowledge while identifying the live
endpoints used. A live-data source label does not replace authorization
or prove that the returned business data is correct.


### Customer enquiry-bid retrieval

Customer questions about bids on their own enquiries are a live-data path,
not a Qdrant/RAG lookup. The deterministic classifier evaluates the
bid-specific intent before the broader `MY_ENQUIRIES` intent, so wording such
as "Are there vendor bids on any of my enquiries?" is not reduced to an
enquiry-list request. The path is customer-only and still requires the
original user JWT for every private NestJS API call.

| User reference | Retrieval path | Result |
|---|---|---|
| Enquiry UUID | `GET /api/bids/enquiry/{enquiryId}` | Detailed bids for that authorised enquiry. |
| Named enquiry, for example "my Goa enquiry" | `GET /api/enquiries/my`, then exact/normalised title or destination resolution; one match triggers `GET /api/bids/enquiry/{enquiryId}` | Detailed bids, or an explicit not-found/ambiguous response. |
| General reference, for example "any of my enquiries" | `GET /api/enquiries/my` only | Aggregate bid counts from each non-deleted enquiry's `bidCount`; no per-enquiry bid endpoint calls. |

The aggregate response includes the number of enquiries examined, total bid
count, and only enquiries with one or more bids. Named-enquiry resolution is
deliberately conservative: it does not guess between multiple matches. Its
correctness depends on `/api/enquiries/my` returning the complete authorised
enquiry set and a current `bidCount`; verify that NestJS response contract and
pagination behaviour in the deployment environment.

Stable questions such as how bidding works continue through approved RAG
retrieval. The service never substitutes knowledge-base content for a failed
or unavailable personal bid lookup, and it never writes enquiry or bid state.


### Mixed-source regression tests

| Test question | Expected routing |
|---|---|
| Show my latest bookings | Live API only |
| Explain the cancellation policy | RAG only |
| Show my latest bookings and explain the cancellation policy | Live API + RAG |
| How can I cancel my booking? | RAG only |
| Show my booking status and explain refund rules | Live API + RAG |

Validation requirements:

- Verify the correct live-data intent is resolved.
- Verify `use_rag` is enabled for mixed-source requests.
- Verify the correct authenticated customer's data is returned.
- Verify the answer uses the retrieved policy rather than invented rules.
- Verify citations and live-data source metadata.
- Verify failed live-data requests do not produce fabricated personal data.
- Verify existing knowledge-only and live-only behavior remains unchanged.


### Phase 2 implementation and current status

Implemented: dense + BM25 retrieval fused with RRF; optional local
cross-encoder reranking; YAML policy lifecycle metadata and Qdrant eligibility
filters; `CURRENT` versus Qdrant alias authority checks; live API routing;
grounding/retrieval evaluation tools; and structured-output truncation
handling.

The RAG customer-support scope is integrated for the current release. The
platform-purpose knowledge update was published and indexed as version
`48fa84f6d107`; the service authority check matched `CURRENT` to the Qdrant
alias, retrieval returned the new overview chunk, and the platform-overview
question was smoke-tested successfully. The current implementation is covered
by the full test suite (769 passed, 44 deselected at the latest recorded run).
Treat these test results as a code baseline, not a substitute for deployment-
specific provider and NestJS contract checks.

The latest 15-case retrieval report measured hybrid Recall@5 **0.973**, MRR
**0.950**, nDCG **0.937**, and mean latency **2.14 s**. In the same run,
reranking scored lower (Recall@5 **0.940**, MRR **0.922**, nDCG **0.911**) and
was slower (**3.64 s**); therefore serving reranking remains disabled.

The current support/RAG feature phase is complete for the agreed scope. The
latest grounding report predates later structured-output, citation, and
support-routing changes: judge coverage was **46.7%** (8 judge errors),
citation precision **70.0%**, and citation recall **71.6%**. These figures are
historical and must not be presented as validation of the latest implementation.
For wider production rollout, rerun grounding and review per-case findings,
validate NestJS endpoints/auth/decryption in the target environment, and run
deployment/configuration/latency checks. The current evaluation reports are
`retrieval-reranked-phase2.json` and
`grounding-report-phase2.json`; detailed interpretation and commands are in
[`docs/hybrid_retrieval.md`](docs/hybrid_retrieval.md).

On 2026-11-16, Qdrant Cloud diagnostics traced an HTTP 404 to an outdated,
hardcoded physical collection name. The diagnostic now resolves the active
physical collection through the configured Qdrant alias. REST and gRPC returned
identical ordered retrieval results in the comparison; REST had lower median
and P95 latency in that run, so serving remains on REST. These latency results
are specific to that endpoint and run.

---

## Authentication

### Current target: NestJS gateway authentication

All three user-facing AI routes have one target security boundary: NestJS
validates the user JWT, derives user role/audience and allowed AI capabilities,
then calls this private AI service. NestJS supplies the original Bearer token
plus a signed, short-lived principal assertion. The AI service checks the
assertion before it starts Chat Safety, Enquiry, KB retrieval, or a live-data
request.

The AI service keeps the user JWT opaque: it never decodes, logs, or persists
it. When a question needs personal live data (for example, a coins balance),
the service forwards the original JWT to the appropriate NestJS API; NestJS
then authorizes that resource read again.

```ini
# Production target, after NestJS implements the signed-header contract
AI_AUTH_MODE=gateway
AI_GATEWAY_AUTH_SECRET=<same-long-random-secret-in-NestJS-and-AI>
```

The gateway assertion contains a verified user ID, `customer` or `vendor`
audience, allowed scopes, and a short expiry. Required scopes are
`ai:chat-safety`, `ai:enquiry:understand`, and `ai:support:ask`. For Support,
the client-provided `audience` cannot differ from this verified audience.

See [the NestJS-to-AI gateway contract](docs/auth_gateway_contract.md) for
the exact headers, HMAC signing process, and deployment protections. The AI
service must not be publicly reachable; frontend requests go through NestJS.

### Legacy migration mode (temporary)

Until NestJS sends the signed assertion, use:

```ini
AI_AUTH_MODE=legacy_service_token
GUARDRAIL_API_TOKEN=<existing-service-token>
AI_GATEWAY_AUTH_SECRET=<new-shared-gateway-secret>
```

In legacy mode, Chat Safety and Enquiry use `GUARDRAIL_API_TOKEN`. Support
accepts a non-empty Bearer token and forwards it for live reads, but its
KB-only path is not truly JWT-verified. Because it has no verified principal
subject, Support also cannot store or load server-managed conversation history.
Do not retain this mode for production after NestJS gateway integration is
available.

### Legacy behavior retained during migration

### 1. Inbound service-to-service

Both `/api/v1/validate-message` and `/api/v1/enquiry/understand` are
called by NestJS with a shared service token:

```
Authorization: Bearer <GUARDRAIL_API_TOKEN>
```

This token is **not** a user JWT. It carries no user identity, role, or
permissions. Comparison uses `secrets.compare_digest`.

The shared dependency lives in `app/core/service_auth.py` as
`verify_service_token`. It is re-exported by Chat Safety's
`dependencies.py` for backward compatibility.

### 2. Outbound user JWT forwarding (AI Support)

`/api/v1/support/ask` requires a bearer JWT. Its support service passes the
token explicitly to live-data fetchers, which forward it unchanged to
authorized NestJS endpoints. NestJS authorizes against the user's real
identity. Public catalogue calls may omit the token.

The AI service treats the token as **opaque**:

- Never decoded, validated, or logged.
- Never persisted (not in Redis, not in state, not on disk).
- Forwarded unchanged on every outbound call within the same request.

### 3. The boundary — do not forward user JWTs to service-to-service routes

`auth_context_middleware` only captures the user JWT for routes under
`USER_JWT_ROUTE_PREFIXES`. `/api/v1/validate-message` and
`/api/v1/enquiry/understand` are excluded and explicitly clear the
context. The support route currently reads and validates its bearer token
in the route handler and passes it explicitly to the support service; it
does not rely on the request auth context.

This prevents a service token from being captured as a user JWT and
forwarded to NestJS as if it were one. See
`tests/integration/test_auth_boundary.py`. Do not add a route to the
allow-list unless it genuinely acts on behalf of a logged-in user.

### Precedence (outbound)

| Situation | Header sent to NestJS |
|---|---|
| User JWT present | `Authorization: Bearer <user-jwt>` |
| No user JWT, service key present | `Authorization: Bearer <SWABI_API_KEY>` |
| Neither | No `Authorization` header |

### Where it lives in code

- `app/core/service_auth.py` — inbound service-token check.
- `app/core/auth_context.py` — request-scoped user-JWT contextvar.
- `app/main.py` — `auth_context_middleware`, `USER_JWT_ROUTE_PREFIXES`.
- `app/swabi/client.py` — `_headers()` applies the outbound precedence.

---

## Requirements

- Python 3.11+
- Redis 7+ (local, or remote URL)
- A Groq API key (required)
- A Gemini API key (optional — enables the Chat Safety fallback)

## Local setup (no Docker)

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
cp .env.example .env
# edit .env with at minimum:
#   GROQ_API_KEY=<your key>
#   GUARDRAIL_API_TOKEN=<generate a long random string>
#   REDIS_URL=redis://localhost:6379/0
```

Generate the service token:

```bash
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

### Run Redis locally

```bash
redis-server
redis-cli ping   # → PONG
```

### Run the AI service

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health` — liveness
- `GET /ready` — readiness (checks Redis)
- `GET /metrics` — Prometheus metrics
- `POST /api/v1/validate-message` — Chat Safety
- `POST /api/v1/enquiry/understand` — Enquiry Understanding
- `GET /docs` — OpenAPI UI

### Smoke test

The direct-call examples below use `AI_AUTH_MODE=legacy_service_token`.
In gateway mode, call through NestJS using the signed headers documented in
[`docs/auth_gateway_contract.md`](docs/auth_gateway_contract.md).
Enquiry traveller categories use these age bands: child 0-11, adult 12-59, senior 60+.

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/api/v1/validate-message \
  -H "Authorization: Bearer $GUARDRAIL_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"Call me at 9876543210"}'

curl -X POST http://localhost:8000/api/v1/enquiry/understand \
  -H "Authorization: Bearer $GUARDRAIL_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"5-day family trip to Manali in December for 2 adults and two children aged 7 and 11."}'
```

---

## Configuration

All configuration lives in `app/core/config.py::Settings`. Field names are
lower-case Pydantic names; upper-case properties exist as read-only
aliases for legacy guardrail code compatibility.

**Required with no default:**

- `GROQ_API_KEY`
- `GUARDRAIL_API_TOKEN`

Gateway mode also requires `AI_GATEWAY_AUTH_SECRET`, shared only between the
NestJS and AI-service environments. `AI_AUTH_MODE` defaults to `gateway`;
set it to `legacy_service_token` only during the NestJS migration described
above.

**Everything else has a development-safe default.**

Key settings:

| Variable | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model |
| `GROQ_CHAT_URL` | `https://api.groq.com/openai/v1/chat/completions` | Groq endpoint |
| `LLM_TIMEOUT` | `60` | Seconds |
| `LLM_MAX_RETRIES` | `2` | |
| `LLM_MAX_TOKENS` | `512` | Moderation JSON is small, but reasoning models spend 80–150 tokens on internal reasoning before emitting JSON. 128 caused `json_validate_failed`; 512 leaves headroom. |
| `GROQ_MAX_CONCURRENT_REQUESTS` | `1` | Maximum in-flight Groq requests per process |
| `GROQ_TPM_LIMIT` | unset | Optional TPM override; otherwise learned from Groq response headers or rate-limit errors |
| `GROQ_TPM_TARGET_UTILIZATION` | `0.75` | Fraction of the detected/configured TPM limit to reserve |
| `GROQ_TPM_WINDOW_SECONDS` | `60` | Rolling token-budget window |
| `LLM_TEMPERATURE` | `0.0` | |
| `LLM_CONSENSUS_ATTEMPTS` | `1` | Single call per message by default. |
| `LLM_FALLBACK_ENABLED` | `true` | Enables Gemini fallback when a key is present |
| `GEMINI_API_KEY` | `""` | Empty disables the fallback |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | |
| `GEMINI_TIMEOUT_SECONDS` | `30` | Wall-clock cap for the fallback |
| `LLM_CIRCUIT_FAILURE_THRESHOLD` | `5` | |
| `LLM_CIRCUIT_OPEN_SECONDS` | `60` | |
| `SUPPORT_MAX_CONTEXT_CHUNKS` | `5` | Maximum retrieved chunks passed to RAG answer generation. |
| `SUPPORT_MAX_CHUNK_CHARS` | `1200` | Per-chunk context truncation limit. |
| `SUPPORT_ANSWER_MAX_TOKENS` | `1536` | Completion budget for structured support answers; truncated structured output retries with a larger budget. |
| `RAG_RERANKER_ENABLED` | `false` | Cross-encoder reranking is optional and currently disabled based on the latest benchmark. |
| `RAG_RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Local reranker model used when enabled. |
| `LOG_FORMAT` | `json` | `json` or `text` |
| `REDIS_URL` | `redis://localhost:6379/0` | Empty disables Redis |
| `SUPPORT_CONVERSATION_TTL_SECONDS` | `1800` | Inactivity TTL for a server-managed support conversation; minimum 60 seconds. |
| `SUPPORT_CONVERSATION_MAX_TURNS` | `10` | Maximum retained exchanges per conversation; Redis retains twice this number of messages. |
| `ENABLE_ENQUIRY_RESPONSE_CACHE` | `false` | Enables Redis caching for successful enquiry-understanding responses. |
| `ENQUIRY_SESSION_TTL_SECONDS` | `86400` | Inactivity lifetime of server-managed enquiry follow-up state; refreshed on read; minimum 60 seconds. |
| `ENQUIRY_RESPONSE_CACHE_TTL_SECONDS` | `900` | Lifetime of an enquiry response cache entry. |
| `ENQUIRY_RESPONSE_CACHE_LOCK_TTL_SECONDS` | `210` | Ownership-lock lifetime for an in-flight enquiry request. |
| `ENQUIRY_RESPONSE_CACHE_LOCK_WAIT_SECONDS` | `210` | Maximum duplicate-request wait for the lock owner's result. |
| `ENABLE_SUPPORT_RAG_RESPONSE_CACHE` | `false` | Enables response caching for eligible static support RAG answers. |
| `SUPPORT_RAG_RESPONSE_CACHE_TTL_SECONDS` | `900` | Lifetime of a static support answer cache entry. |
| `SUPPORT_RAG_RESPONSE_CACHE_LOCK_TTL_SECONDS` | `210` | Ownership-lock lifetime for an in-flight static support answer. |
| `SUPPORT_RAG_RESPONSE_CACHE_LOCK_WAIT_SECONDS` | `210` | Maximum duplicate-request wait for a static support cache result. |

Groq TPM pacing does not assume an 8,000-token quota. It learns the model's
reported limit and leaves the configured utilization headroom. Redis shares
reservations between workers; without Redis, pacing is process-local. Set
`GROQ_TPM_LIMIT` only when you need to override the provider-reported quota.

Never commit `.env`. The template is `.env.example`.

See [`docs/architecture.md`](docs/architecture.md) §8 for the full list.

---

## Testing

```bash
# Default run: unit + integration with mocks. No live providers.
pytest

# Live-provider tests (opt-in; requires real GROQ_API_KEY in .env).
pytest -m integration -v

# Lint and format.
ruff check .
ruff format --check .

# Compare dense, BM25, and hybrid retrieval against the labeled query set.
python scripts/evaluate_retrieval.py --k 5

# Compare hybrid RRF with the local FastEmbed/ONNX cross-encoder. Model
# weights are downloaded on first use.
python scripts/evaluate_retrieval.py --k 5 --include-reranked

# Test different hybrid fusion settings.
python scripts/evaluate_retrieval.py --k 5 --rrf-rank-constant 20 --candidate-multiplier 2

# Generate support answers, score evidence/citations, and optionally use the
# configured LLM provider to judge semantic support.
python scripts/evaluate_grounding.py
python scripts/evaluate_grounding.py --judge --output grounding-report.json

# Live Qdrant connectivity and REST-vs-gRPC diagnostic (uses configured
# Qdrant access and generates a query embedding).
python scripts/diagnose_qdrant_latency.py
```

Retrieval evaluation requires the current knowledge index to be published
and its Qdrant alias to be authoritative. The initial labeled set lives at
[`app/evaluation/datasets/retrieval_v1.json`](app/evaluation/datasets/retrieval_v1.json);
review and expand its relevance labels as the knowledge base evolves.
Each query may label multiple relevant chunks when the answer spans
several passages. The evaluator reports Precision@k, Recall@k, MRR@k,
nDCG@k, and mean retrieval latency.
BM25 indexes are cached by published index version, audience, area, and UTC
date; each new filter scope incurs one initial corpus load, then reuses the
in-memory index. Retrieval pins dense and BM25 searches to the verified
published version. Use `--rrf-rank-constant` and `--candidate-multiplier`
to evaluate settings without changing production defaults (60 and 4). Add
`--include-reranked` to evaluate the same fused candidate pool with the local
cross-encoder and report quality/latency deltas against hybrid. Reranking
remains disabled in serving by default until its benchmark impact and
operational cost are reviewed; enable it with `RAG_RERANKER_ENABLED=true`.

Grounding evaluation generates answers through the support service and
compares retrieved/cited chunk IDs with the labeled evidence IDs in the
retrieval dataset. `--judge` additionally sends the question, answer, and
retrieved chunks to the configured LLM provider for semantic answer/citation
support scores; use only with approved evaluation data and expect provider
cost and latency. Judge coverage and per-case errors are reported; a failed
judge case does not prevent later cases from being evaluated. Deterministic
metrics are preserved for all cases.

Test layout:

- `tests/unit/` — pure logic, mocked dependencies.
- `tests/integration/` — FastAPI `TestClient`, mocked external calls.
- `tests/contract/` — public API shape guards.
- Live-provider tests are marked `@pytest.mark.integration` and excluded
  from the default run via `addopts = "-m 'not integration'"`.

---

## Project layout

```
app/
├── main.py                     FastAPI app: routes, middleware, handlers
├── core/                       Config, logging, exceptions, Redis,
│                               auth context, service auth
├── llm/                        Shared LLM gateway (Groq via httpx, retries)
├── capabilities/
│   ├── chat_safety/            Chat Safety
│   ├── enquiry/                Enquiry extraction and follow-up
│   │   ├── prompts.py          Extraction instructions + version
│   │   ├── schemas.py          Extraction and API models
│   │   ├── service.py          Normalization + clarification logic
│   │   └── session_store.py    Redis persistence for clarification sessions
│   └── support/                RAG support, intent routing, live data
├── observability/              Counters, circuit breaker, request middleware
├── api/routes/                 health, metrics, chat_safety, enquiry, support
├── swabi/                      NestJS transport helpers and response crypto
├── rag/                        Ingestion, policy lifecycle, Qdrant, hybrid retrieval/reranking
├── graph/                      LangGraph foundation
└── evaluation/                 Datasets, retrieval + grounding evaluation

tests/{unit,integration,contract}/
scripts/                         Ingestion and evaluation CLIs

docs/
├── architecture.md
├── guardrail_integration_plan.md
├── gdv1_test_verification.md
├── phase_guardrail_integration_report.md
└── phase_enquiry_report.md
```

---

## Scope

### Included

- FastAPI application with `/health`, `/ready`, `/metrics`.
- `POST /api/v1/validate-message` — Chat Safety.
- `POST /api/v1/enquiry/understand` — Enquiry Understanding.
- `POST /api/v1/support/ask` — authenticated RAG support with authorized
  live NestJS API reads.
- Shared LLM gateway with retries, timeouts, structured output.
- Swabi HTTP client (no direct DB access).
- Shared service-to-service authentication.
- Request ID correlation, structured logging, safe logging helpers.
- Redis connection manager.
- RAG ingestion and hybrid retrieval over the published knowledge base
  (BM25 keyword search + dense vector search with Reciprocal Rank Fusion).
- AI Support with audience-aware answers, YAML policy lifecycle metadata,
  Qdrant policy filters, local `CURRENT`/alias authority checks, and live API
  integration.
- Retrieval and grounding evaluation tools; optional cross-encoder reranking
  (disabled by default based on the latest 15-case benchmark).
- Per-provider circuit breakers and fail-open on outage (Chat Safety).
- Connection pooling for Groq calls.
- Unit / integration / contract tests.

### Explicitly NOT included

- Bid analyzer, semantic matching.
- Autonomous agents, payments, wallet, escrow operations.
- Docker / Kubernetes / cloud infrastructure.
- Direct database access from Python.
- Async connection pooling (only the sync path pools today).
- Enquiry creation on the AI service (the frontend posts it directly).

---

## Production release gates

The Chat Safety integration is ready for review. Before production
traffic, the following must be closed:

- [ ] Fail-open policy approved in writing by the Swabi product/backend owner.
- [ ] Token rotation procedure documented and rehearsed once on staging.
- [ ] Deployment worker count decided and documented.
- [ ] Rate-limit expectation confirmed with the NestJS team.
- [ ] Manager sign-off on the failure policy and the auth boundary.

Enquiry Understanding is a read-only extraction and does not raise the
same failure-policy questions.

The RAG customer-support feature phase is complete for the current agreed
scope. The knowledge update for the Swabi overview was published, indexed,
and smoke-tested against the active development index. This is distinct from
production rollout acceptance; deployment-specific checks still include:

- [ ] Rerun grounding against the latest answer-generation and citation code;
  review semantic judge coverage and per-case findings. The checked-in report
  predates those changes.
- [ ] Verify real NestJS endpoint response shapes, JWT forwarding, decryption,
  empty results, and error handling for customer, vendor, and public intents.
- [ ] Exercise stale `CURRENT`/Qdrant-alias mismatch rejection and confirm
  recovery after a policy update in the target deployment.
- [ ] Run deployment-specific latency, configuration/secrets, logging, and
  service-behavior checks.

The last recorded full test run passed 769 tests with 44 deselected. It is a
code regression baseline, not a substitute for the external-service checks
above. For a knowledge release, run `python -m scripts.rag_ingest --release`,
then `python -m scripts.rag_index --version <version>` with the version
reported by ingestion. Confirm `data/rag_index/CURRENT` matches the Qdrant
alias before serving RAG requests; the service fails closed on a mismatch.

The current package API accepts only `page`, `limit`, and `destination`.
Season, travel-date availability, budget, and traveler-count matching remain
unavailable until NestJS exposes those filters and corresponding data.

---

## Further reading

- [`docs/architecture.md`](docs/architecture.md) — reference for future
  contributors and new capabilities.
- [`docs/guardrail_integration_plan.md`](docs/guardrail_integration_plan.md) —
  the Chat Safety integration plan.
- [`docs/gdv1_test_verification.md`](docs/gdv1_test_verification.md) —
  test-suite audit for the guardrail move.
- [`docs/phase_guardrail_integration_report.md`](docs/phase_guardrail_integration_report.md) —
  final report for the Chat Safety integration.
- [`docs/phase_enquiry_report.md`](docs/phase_enquiry_report.md) —
  final report for the Enquiry Understanding phase.
- [`docs/hybrid_retrieval.md`](docs/hybrid_retrieval.md) — how hybrid RAG
  retrieval works, how it is evaluated, and how to run tuning experiments.
