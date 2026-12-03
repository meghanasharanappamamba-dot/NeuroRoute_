# Requirements Document

## Introduction

NeuroRoute is an intelligent inference orchestration system that dynamically routes user requests to the most appropriate AI model, reasoning path, or tool based on task complexity, expected answer quality, latency, and cost. The system exposes a FastAPI backend and a Streamlit frontend, targeting a six-day hackathon timeline with a modular, testable architecture.

The Day 1 scope focuses on the structural foundation: project scaffolding, a health endpoint, a rule-based (heuristic) query analyzer, a deterministic routing engine, three route definitions (Quick, Balanced, Reasoning), a mock LLM provider, a chat endpoint, a basic Streamlit UI, and unit tests for every Day 1 module. ML model training and paid API integration are explicitly out of scope for Day 1.

Days 2–6 progressively introduce ML-based classification, real LLM provider integration, response verification, cost/latency tracking, feedback-driven optimization, benchmarking, and an analytics dashboard.

---

## Glossary

- **API_Server**: The FastAPI application that exposes HTTP endpoints to clients.
- **Query_Analyzer**: The component that inspects an incoming query and produces a `QueryProfile` describing task type, complexity, and routing hints.
- **Heuristic_Analyzer**: The Day 1 rule-based implementation of `Query_Analyzer`, using keyword and length heuristics rather than ML.
- **ML_Classifier**: The Day 2+ scikit-learn implementation of `Query_Analyzer`, using TF-IDF vectorization and Logistic Regression.
- **Routing_Engine**: The component that maps a `QueryProfile` to a `Route` and selects the LLM provider to invoke.
- **Route**: One of the named execution paths — `quick`, `balanced`, `reasoning`, `code` (optional), `rag` (optional).
- **QueryProfile**: A structured object containing `task_type`, `complexity_score`, `estimated_tokens`, and `routing_hints`.
- **RouteDecision**: A structured object containing the selected `route`, `provider_id`, `rationale`, and `confidence_score`.
- **LLM_Provider**: An abstraction over a language model back-end (real or mock) that accepts a prompt and returns a `ProviderResponse`.
- **Mock_Provider**: The Day 1 LLM_Provider implementation that returns deterministic, pre-scripted responses without calling any external API.
- **Provider_Registry**: The component that holds the set of registered LLM_Providers and resolves a `provider_id` to a concrete `LLM_Provider` instance.
- **Response_Verifier**: The Day 3+ component that evaluates a `ProviderResponse` for confidence and decides whether to escalate to a higher route.
- **Cost_Tracker**: The component that records token usage, latency, and cost for each inference call.
- **Feedback_Store**: The SQLite-backed store for user feedback and routing outcome records used by the feedback-driven optimizer.
- **Routing_Optimizer**: The Day 5 component that re-ranks route selection weights based on aggregated feedback signals.
- **Benchmark_Runner**: The component that replays a fixed query set against NeuroRoute and against a fixed-model baseline, then records comparative metrics.
- **Analytics_Dashboard**: The Streamlit page that visualizes routing traces, cost breakdowns, latency distributions, and feedback scores.
- **Routing_Trace**: An immutable log record capturing the full decision chain for a single request: `QueryProfile`, `RouteDecision`, `ProviderResponse`, verification result, and cost data.
- **Health_Response**: The JSON payload returned by `GET /health`.
- **Chat_Request**: The JSON payload accepted by `POST /chat`.
- **Chat_Response**: The JSON payload returned by `POST /chat`.
- **Confidence_Score**: A float in [0.0, 1.0] representing the system's self-assessed certainty in a routing decision or response quality.
- **Complexity_Score**: A float in [0.0, 1.0] representing the assessed difficulty of a query.

---

## Requirements

---

### Requirement 1: Project Structure and Module Scaffolding

**User Story:** As a developer, I want a consistent, documented project layout so that every contributor knows where to put new code and how modules relate to one another.

**Day 1 scope.**

#### Acceptance Criteria

1. THE API_Server SHALL expose a module hierarchy that separates `api/`, `analyzer/`, `router/`, `providers/`, `tracking/`, `feedback/`, `benchmarking/`, and `dashboard/` packages under a single top-level `neuroroute/` source directory, where each package directory contains an `__init__.py` file so that it is importable as a Python package.
2. THE API_Server SHALL load all configuration values (API keys, database paths, log levels, provider URLs) exclusively from environment variables or a `.env` file; no configuration values SHALL be hardcoded in source files.
3. IF a required environment variable is absent at startup, THEN THE API_Server SHALL exit with a non-zero status code and emit an error message identifying each missing variable by name before any network port is bound.
4. WHEN the project is cloned and dependencies are installed via `pip install -r requirements.txt`, THE API_Server SHALL start without import errors.
5. THE API_Server SHALL include a `README.md` at the project root documenting the directory layout, setup instructions, and the command to start each service.
6. WHEN a module does not yet have a production implementation, THE API_Server SHALL provide a stub file containing at minimum a module docstring and a `NotImplementedError`-raising placeholder, so that imports resolve without failure.

---

### Requirement 2: Health Endpoint

**User Story:** As an operator, I want a `GET /health` endpoint so that I can verify the service is running and all required subsystems are reachable.

**Day 1 scope.**

#### API Contract

**Request:**
```
GET /health
```
No request body. No required headers beyond standard HTTP.

**Response (200 OK — healthy):**
```json
{
  "status": "ok",
  "version": "<semver string>",
  "timestamp": "<ISO-8601 UTC datetime with millisecond precision>",
  "components": {
    "query_analyzer": "ok",
    "routing_engine": "ok",
    "provider_registry": "ok",
    "cost_tracker": "ok"
  }
}
```

**Response (503 Service Unavailable — degraded):**
```json
{
  "status": "degraded",
  "version": "<semver string>",
  "timestamp": "<ISO-8601 UTC datetime with millisecond precision>",
  "components": {
    "query_analyzer": "ok",
    "routing_engine": "error",
    "provider_registry": "ok",
    "cost_tracker": "ok"
  }
}
```

#### Acceptance Criteria

1. WHEN a client sends `GET /health`, THE API_Server SHALL respond within 200 ms measured from request receipt to first byte, under zero concurrent requests.
2. WHEN all registered components pass their self-check, THE API_Server SHALL return HTTP 200 with `"status": "ok"` and all `components` values equal to `"ok"`.
3. WHEN any registered component fails its self-check, THE API_Server SHALL return HTTP 503 with `"status": "degraded"` and SHALL set the value of the failing component's key to `"error"` in the `components` map, leaving all passing components set to `"ok"`.
4. THE API_Server SHALL include a `version` string conforming to Semantic Versioning (MAJOR.MINOR.PATCH) in every health response; within a single process lifetime, the version SHALL not decrease.
5. THE API_Server SHALL include an ISO-8601 UTC `timestamp` with millisecond precision in every health response.
6. WHEN a new subsystem is added, THE API_Server SHALL require a corresponding entry in the `components` map before the health endpoint is considered complete for that subsystem.
7. WHEN the health check handler itself encounters an unexpected internal error, THE API_Server SHALL return HTTP 500 with `"status": "error"` and a `detail` field describing the internal failure.

**Correctness property:** FOR ALL health responses, every key present in `components` SHALL have a value of either `"ok"` or `"error"`, and `status` SHALL be `"ok"` if and only if every component value equals `"ok"`.

---

### Requirement 3: Heuristic Query Analyzer (Day 1)

**User Story:** As a routing engine, I want a rule-based query analyzer so that I can classify incoming queries by complexity and task type without requiring a trained ML model.

**Day 1 scope. ML_Classifier replaces this component on Day 2.**

#### Acceptance Criteria

1. WHEN the Heuristic_Analyzer receives a query string with at least one non-whitespace character, THE Heuristic_Analyzer SHALL return a `QueryProfile` containing `task_type`, `complexity_score`, and `estimated_tokens` within 10 ms of invocation.
2. THE Heuristic_Analyzer SHALL assign `task_type` to exactly one of: `factual`, `analytical`, `creative`, `code`, `conversational`; if no rule matches, `task_type` SHALL default to `conversational`.
3. THE Heuristic_Analyzer SHALL compute `complexity_score` as a float in [0.0, 1.0] by combining the following measurable text signals: word count normalized to a [0.0, 1.0] range with a ceiling at 200 words, sentence count normalized to a [0.0, 1.0] range with a ceiling at 20 sentences, presence of multi-step keywords (`explain`, `compare`, `analyze`, `implement`, `describe`, `evaluate`) contributing a fixed additive weight, and presence of at least one code-block marker (triple backtick or `<code>` tag) contributing a fixed additive weight; the final score SHALL be clamped to [0.0, 1.0].
4. THE Heuristic_Analyzer SHALL set `estimated_tokens` to `max(1, round(len(query.split()) * 1.3))` as a positive integer.
5. IF the query string is empty or contains only whitespace characters, THEN THE Heuristic_Analyzer SHALL raise a `ValueError` with the message `"Query must be a non-empty string"` and SHALL NOT return a `QueryProfile`.
6. THE Heuristic_Analyzer SHALL be fully deterministic: for any given input string `q`, every invocation of `analyze(q)` SHALL return a `QueryProfile` with identical `task_type`, `complexity_score`, and `estimated_tokens` values.
7. THE Heuristic_Analyzer SHALL expose a `HealthCheck` method that returns the boolean `True`, executes in under 5 ms, and produces no observable side effects such as writes, network calls, or state mutations.
8. WHEN the Heuristic_Analyzer receives a query string exceeding 10,000 characters, THE Heuristic_Analyzer SHALL still return a valid `QueryProfile` within 50 ms and SHALL NOT raise an exception.

**Correctness properties:**
- FOR ALL non-empty query strings `q`, `Heuristic_Analyzer.analyze(q).complexity_score` SHALL be in [0.0, 1.0].
- FOR ALL non-empty query strings `q`, `Heuristic_Analyzer.analyze(q).estimated_tokens` SHALL equal `max(1, round(len(q.split()) * 1.3))`.
- FOR ALL non-empty query strings `q`, `Heuristic_Analyzer.analyze(q)` called twice SHALL return equal objects (determinism / idempotence property).
- FOR ALL empty strings or whitespace-only strings `q`, `Heuristic_Analyzer.analyze(q)` SHALL raise `ValueError`.
- FOR ALL non-empty query strings `q`, `Heuristic_Analyzer.analyze(q).task_type` SHALL be one of `factual`, `analytical`, `creative`, `code`, `conversational`.

---

### Requirement 4: ML-Based Query Classifier (Day 2)

**User Story:** As a routing engine, I want an ML-based query classifier so that routing decisions are based on learned patterns rather than hand-crafted rules.

**Day 2 scope. Must NOT be trained or invoked on Day 1.**

#### Acceptance Criteria

1. THE ML_Classifier SHALL use a scikit-learn pipeline consisting of `TfidfVectorizer` followed by `LogisticRegression`.
2. WHEN trained, THE ML_Classifier SHALL accept a list of `(query_string, label)` pairs containing at least 2 samples per label and produce a serialized model artifact.
3. IF the training input list is empty, contains fewer than 2 samples per label, or contains a label not in the five valid task types defined in Requirement 3, THEN THE ML_Classifier SHALL raise an error indicating the invalid training input and produce no artifact.
4. WHEN the serialized model artifact is present and loadable at startup, THE ML_Classifier SHALL load it without retraining.
5. IF the serialized model artifact is absent at startup, THEN THE ML_Classifier SHALL fall back to the Heuristic_Analyzer for all subsequent `analyze` calls during that process lifetime and emit a warning log entry indicating the artifact was not found.
6. IF the serialized model artifact is present at startup but cannot be loaded (corrupt, incompatible, or unreadable), THEN THE ML_Classifier SHALL fall back to the Heuristic_Analyzer for all subsequent `analyze` calls during that process lifetime and emit a warning log entry indicating the artifact could not be loaded.
7. THE ML_Classifier SHALL expose the same `analyze(query: str) -> QueryProfile` interface as the Heuristic_Analyzer, ensuring the Routing_Engine requires no changes on Day 2.
8. WHEN producing a `QueryProfile`, THE ML_Classifier SHALL populate `confidence_score` with the highest class probability returned by `LogisticRegression.predict_proba`.
9. THE ML_Classifier SHALL not use any training data fabricated to show artificially high accuracy; any reported accuracy figures SHALL be computed on a held-out validation split comprising at least 20% of the available labeled samples.

**Correctness properties:**
- FOR ALL query strings `q`, `ML_Classifier.analyze(q).task_type` SHALL be one of the five valid task types defined in Requirement 3.
- FOR ALL query strings `q`, `ML_Classifier.analyze(q).confidence_score` SHALL be in [0.0, 1.0].
- Round-trip property: a `QueryProfile` serialized to JSON and deserialized SHALL equal the original object.

---

### Requirement 5: Routing Engine

**User Story:** As the API server, I want a routing engine so that each query is dispatched to the route and provider best suited to its complexity and task type.

**Day 1 scope (deterministic rules). Feedback-driven weight adjustment added Day 5.**

#### Route Definitions

| Route | Trigger condition | Characteristics |
|---|---|---|
| `quick` | complexity_score < 0.35 | Low latency, lowest cost, least capable model |
| `balanced` | 0.35 ≤ complexity_score < 0.70 | Moderate latency and cost |
| `reasoning` | complexity_score ≥ 0.70 | Highest capability, highest cost, highest latency |
| `code` | task_type == "code" (optional) | Code-specialized model or prompt |
| `rag` | routing_hints contains "retrieval" (optional) | Retrieval-augmented generation path |

#### Acceptance Criteria

1. WHEN the Routing_Engine receives a `QueryProfile`, THE Routing_Engine SHALL return a `RouteDecision` within 5 ms (excluding provider invocation).
2. IF `QueryProfile.complexity_score` is outside the range [0.0, 1.0], THEN THE Routing_Engine SHALL reject the request and return an error indicating the `complexity_score` is out of range without selecting a route.
3. IF `complexity_score < 0.35` and no optional route condition applies, THEN THE Routing_Engine SHALL select `quick`.
4. IF `0.35 ≤ complexity_score < 0.70` and no optional route condition applies, THEN THE Routing_Engine SHALL select `balanced`.
5. IF `complexity_score ≥ 0.70` and no optional route condition applies, THEN THE Routing_Engine SHALL select `reasoning`.
6. WHERE the `code` route is enabled, IF `task_type == "code"`, THEN THE Routing_Engine SHALL select `code` regardless of `complexity_score`, taking precedence over the `rag` route when both optional conditions apply simultaneously.
7. WHERE the `rag` route is enabled, IF `routing_hints` contains the value `"retrieval"` and `task_type != "code"`, THEN THE Routing_Engine SHALL select `rag`.
8. THE Routing_Engine SHALL populate `RouteDecision.rationale` with a string of 10–500 characters that identifies the selected route name and the condition that triggered selection (complexity threshold, task_type, or routing_hint value).
9. THE Routing_Engine SHALL populate `RouteDecision.confidence_score` with `QueryProfile.confidence_score` when that field is present and is a value in [0.0, 1.0], or `1.0` when that field is absent.
10. IF no registered provider supports the selected route and a provider supporting `balanced` exists, THEN THE Routing_Engine SHALL fall back to `balanced` and set `RouteDecision.rationale` to indicate the originally selected route had no available provider.
11. IF no registered provider supports the selected route and no provider supporting `balanced` exists, THEN THE Routing_Engine SHALL return an error indicating no provider is available without returning a `RouteDecision`.
12. THE Routing_Engine SHALL expose a `HealthCheck` method that returns `True` without side effects.

**Correctness properties:**
- FOR ALL `QueryProfile` objects with `complexity_score` in [0.0, 1.0], the selected route SHALL be one of the five defined route names.
- FOR ALL `QueryProfile` objects with `complexity_score < 0.35` and no optional route override, the selected route SHALL be `quick`.
- FOR ALL `QueryProfile` objects with `complexity_score ≥ 0.70` and no optional route override, the selected route SHALL be `reasoning`.
- FOR ALL `QueryProfile` objects with `task_type == "code"` and `code` route enabled, the selected route SHALL be `code`.
- Metamorphic property: increasing `complexity_score` from below 0.35 to above 0.70 (all else equal) SHALL change the route from `quick` to `reasoning`.

---

### Requirement 6: LLM Provider Abstraction

**User Story:** As a routing engine, I want a provider-independent LLM integration layer so that I can swap or add model back-ends without changing routing logic.

**Day 1 scope (Mock_Provider only). Real providers added Day 2.**

#### Acceptance Criteria

1. THE Provider_Registry SHALL define an abstract `LLM_Provider` interface with at minimum the methods: `generate(prompt: str, options: dict) -> ProviderResponse` and `health_check() -> bool`.
2. THE Mock_Provider SHALL implement the `LLM_Provider` interface and SHALL return pre-scripted, deterministic responses keyed on the `route` field of the incoming options dict, where calling `generate` with the same `prompt` and `options` values SHALL always return the identical `ProviderResponse`.
3. THE Mock_Provider SHALL NOT make any network calls; all responses SHALL be generated in-process from static data.
4. WHEN a real provider credential is not configured, THE Provider_Registry SHALL automatically register the Mock_Provider as the sole provider for all routes.
5. THE Provider_Registry SHALL support registering multiple providers and SHALL allow a provider to declare which routes it supports, where each route identifier is a non-empty string of at most 128 characters.
6. WHEN a `provider_id` is resolved that does not correspond to any registered provider, THE Provider_Registry SHALL raise a `ProviderNotFoundError` and SHALL not modify registry state.
7. WHEN a registered provider's `health_check()` returns `False`, THE Provider_Registry SHALL mark that provider as `unavailable` and SHALL not route requests to it until a subsequent `health_check()` call returns `True`.
8. THE Mock_Provider SHALL expose a `health_check` method that always returns `True`.
9. IF `generate(prompt, options)` is called with a `route` field value not present in the Mock_Provider's static response map, THEN THE Mock_Provider SHALL raise an `UnknownRouteError` and SHALL not return a `ProviderResponse`.
10. WHEN `Provider_Registry.register(provider)` is called with a provider whose `provider_id` is already registered, THE Provider_Registry SHALL leave the registry in the same state as if the duplicate call had not occurred, without raising an error.

**Correctness properties:**
- FOR ALL routes `r` for which Mock_Provider is registered, `Mock_Provider.generate(prompt, {"route": r})` SHALL return a `ProviderResponse` with a non-empty `text` field.
- Round-trip property: `ProviderResponse` serialized to JSON and deserialized SHALL equal the original object.
- Idempotence: calling `Provider_Registry.register(provider)` twice with the same provider SHALL leave the registry in the same state as calling it once.

---

### Requirement 7: Chat Endpoint

**User Story:** As a client application, I want a `POST /chat` endpoint so that I can submit queries and receive routed AI responses along with routing metadata.

**Day 1 scope.**

#### API Contract

**Request:**
```
POST /chat
Content-Type: application/json

{
  "query": "<non-empty string, 1–4000 characters>",
  "session_id": "<optional string>",
  "options": {
    "force_route": "<optional: quick|balanced|reasoning|code|rag>",
    "max_tokens": "<optional positive integer, 1–32000>",
    "stream": "<optional boolean, default false>"
  }
}
```

**Response (200 OK):**
```json
{
  "response": "<model response text>",
  "route_used": "<quick|balanced|reasoning|code|rag>",
  "provider_id": "<string>",
  "confidence_score": "<float in [0.0, 1.0]>",
  "latency_ms": "<non-negative integer>",
  "token_usage": {
    "prompt_tokens": "<non-negative integer>",
    "completion_tokens": "<non-negative integer>",
    "total_tokens": "<non-negative integer>"
  },
  "routing_trace_id": "<UUID v4 string>"
}
```

**Response (400 Bad Request):**
```json
{
  "error": "invalid_request",
  "detail": "<human-readable explanation>"
}
```

**Response (503 Service Unavailable):**
```json
{
  "error": "provider_unavailable",
  "detail": "<human-readable explanation>"
}
```

#### Acceptance Criteria

1. WHEN a client sends a `Chat_Request` where `query` is a non-empty string of 1–4000 characters and all other fields conform to the `Chat_Request` schema, THE API_Server SHALL respond with a `Chat_Response` within 2000 ms when the Mock_Provider is active.
2. WHEN `query` is absent or empty in the request body, THE API_Server SHALL return HTTP 400 with `"error": "invalid_request"`.
3. WHEN `options.force_route` is provided and matches a valid route name, THE Routing_Engine SHALL use that route for the request.
4. WHEN `options.force_route` is provided and matches a valid route name, THE Routing_Engine SHALL record the override in the `Routing_Trace`.
5. WHEN `options.force_route` contains an unrecognized route name, THE API_Server SHALL return HTTP 400 with `"error": "invalid_request"`.
6. THE API_Server SHALL assign a unique `routing_trace_id` (UUID v4) to each request and SHALL include it in the response.
7. THE API_Server SHALL record a `Routing_Trace` for every request containing `QueryProfile`, `RouteDecision`, `ProviderResponse`, and `latency_ms`.
8. WHEN all configured providers are unavailable, THE API_Server SHALL return HTTP 503 with `"error": "provider_unavailable"`.
9. THE API_Server SHALL validate the request body against the `Chat_Request` Pydantic model and SHALL return HTTP 400 with `"error": "invalid_request"` if validation fails.
10. THE API_Server SHALL return `token_usage.total_tokens` equal to `prompt_tokens + completion_tokens` in every successful response.
11. WHEN `query` exceeds 4000 characters, THE API_Server SHALL return HTTP 400 with `"error": "invalid_request"`.
12. WHEN `options.max_tokens` is provided and is not a positive integer in the range 1–32000, THE API_Server SHALL return HTTP 400 with `"error": "invalid_request"`.
13. WHEN `options.stream` is `true`, THE API_Server SHALL return HTTP 400 with `"error": "invalid_request"` and a detail indicating that streaming is not supported.

**Correctness properties:**
- FOR ALL valid `Chat_Request` objects, `response.token_usage.total_tokens` SHALL equal `response.token_usage.prompt_tokens + response.token_usage.completion_tokens`.
- FOR ALL valid `Chat_Request` objects, `response.routing_trace_id` SHALL be a valid UUID v4 string.
- FOR ALL valid `Chat_Request` objects, `response.confidence_score` SHALL be in [0.0, 1.0].
- FOR ALL valid `Chat_Request` objects with `options.force_route` set, `response.route_used` SHALL equal `options.force_route`.
- Round-trip property: `Chat_Request` serialized to JSON and deserialized SHALL equal the original object.

---

### Requirement 8: Streamlit Interface (Day 1 Basic)

**User Story:** As a user, I want a web interface so that I can submit queries and view AI responses alongside routing metadata without using a raw HTTP client.

**Day 1 scope (basic chat view). Analytics dashboard added Day 6.**

#### Acceptance Criteria

1. THE Streamlit_UI SHALL render a text input field that accepts queries of 1–2000 characters, a "Submit" button that is disabled when the input is empty, and a response area on the main page.
2. WHEN a user submits a query via the Streamlit_UI, THE Streamlit_UI SHALL send a `Chat_Request` to `POST /chat` and SHALL display the `response` text in the response area.
3. WHEN a response is received, THE Streamlit_UI SHALL display `route_used`, `provider_id`, `latency_ms`, and `token_usage.total_tokens` alongside the response.
4. WHEN the API_Server returns an error response, THE Streamlit_UI SHALL display the `detail` field in a visually distinct error area, separate from the response area, without exposing an unhandled exception traceback.
5. WHEN a request is in flight, THE Streamlit_UI SHALL display a visible loading indicator and SHALL disable the "Submit" button until the response is received or an error is returned.
6. THE Streamlit_UI SHALL read the API base URL from the environment variable `NEUROROUTE_API_URL` with a default of `http://localhost:8000`.
7. THE Streamlit_UI SHALL NOT hardcode any API credentials or model-specific configuration.

---

### Requirement 9: Response Verification and Confidence-Based Escalation (Day 3)

**User Story:** As a user, I want the system to escalate low-confidence responses to a higher route automatically so that I receive higher-quality answers without manually re-submitting.

**Day 3 scope.**

#### Acceptance Criteria

1. WHEN a `ProviderResponse` has a `confidence_score` strictly below the configured escalation threshold (default 0.5, valid range 0.0–1.0 inclusive), THE Response_Verifier SHALL trigger escalation to the next higher route as defined by the escalation order.
2. THE Response_Verifier SHALL define escalation order as: `quick` → `balanced` → `reasoning`.
3. WHEN a response from the `reasoning` route has a `confidence_score` below the threshold, THE Response_Verifier SHALL return that response without further escalation, SHALL set an `escalation_exhausted` flag in the `Routing_Trace`, and SHALL record the `reasoning` route attempt as a trace entry in the `Routing_Trace`.
4. WHEN an escalation step occurs, THE Response_Verifier SHALL record an entry in the `Routing_Trace` containing the route name, the `confidence_score` of the response, and the full `ProviderResponse` for that step.
5. THE Response_Verifier SHALL allow the escalation threshold to be overridden per-request via `Chat_Request.options`, accepting values in the range 0.0–1.0 inclusive.
6. IF `Chat_Request.options` specifies an escalation threshold outside the range 0.0–1.0 or of a non-numeric type, THEN THE Response_Verifier SHALL reject the request and return an error indicating the threshold value is invalid without performing any escalation.
7. THE Response_Verifier SHALL complete all escalation steps within 5000 ms when using the Mock_Provider.

**Correctness properties:**
- FOR ALL responses with `confidence_score >= threshold`, no escalation SHALL occur.
- FOR ALL responses with `confidence_score < threshold` and `route != "reasoning"`, exactly one escalation step SHALL be recorded.
- Metamorphic property: lowering the threshold SHALL never cause fewer escalations on the same input.

---

### Requirement 10: Cost, Token Usage, and Latency Tracking (Day 3)

**User Story:** As an operator, I want per-request cost, token usage, and latency data persisted to a database so that I can audit and optimize inference spend.

**Day 3 scope.**

#### Acceptance Criteria

1. WHEN the final token of a provider response is received (or the response object is returned for non-streaming providers), THE Cost_Tracker SHALL write a record to the SQLite database containing: `routing_trace_id`, `route_used`, `provider_id`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `latency_ms`, `estimated_cost_usd`, and `created_at` as a UTC ISO-8601 timestamp.
2. THE Cost_Tracker SHALL compute `estimated_cost_usd`, rounded to 8 decimal places, from a configurable per-token price table keyed by `provider_id`; IF no price entry exists for the `provider_id` of the request, THEN THE Cost_Tracker SHALL record `0.00000000` and log a warning identifying the missing `provider_id`.
3. WHILE the Mock_Provider is active, WHEN cost figures are displayed, THE Analytics_Dashboard SHALL render a visible text label reading "simulated" adjacent to each cost value.
4. THE Cost_Tracker SHALL expose a query method that accepts a start timestamp and end timestamp, each as a UTC ISO-8601 string, and returns aggregate statistics — total cost, mean latency, and total tokens — for all records whose `created_at` falls within that inclusive range.
5. IF the SQLite database file is unavailable, THEN THE Cost_Tracker SHALL log the error and SHALL NOT block the chat response.

**Correctness properties:**
- FOR ALL tracking records, `total_tokens` SHALL equal `prompt_tokens + completion_tokens`.
- FOR ALL tracking records, `latency_ms` SHALL be a non-negative integer.
- Invariant: the sum of all `total_tokens` over a session SHALL equal the sum of individual `total_tokens` per request.

---

### Requirement 11: Feedback-Driven Routing Optimization (Day 5)

**User Story:** As a user, I want to rate responses so that the routing engine learns which routes produce better outcomes for which query types.

**Day 5 scope.**

#### Acceptance Criteria

1. WHEN a user submits a rating for a completed response, THE Feedback_Store SHALL accept only integer values in the range 1–5; IF the submitted rating is outside this range or not an integer, THEN THE Feedback_Store SHALL return an error indicating the valid range and SHALL NOT persist the record.
2. WHEN a valid rating (integer 1–5) is accepted, THE Feedback_Store SHALL persist the rating alongside the corresponding `routing_trace_id` and a UTC timestamp.
3. THE Routing_Optimizer SHALL aggregate feedback records grouped by `(route, task_type)` and compute mean rating scores.
4. WHEN mean rating for a `(route, task_type)` pair falls below 2.5 on a sample of at least 10 ratings, THE Routing_Optimizer SHALL increase the `complexity_score` threshold that promotes queries of that `task_type` to the next higher route by 0.1, up to a maximum of 1.0.
5. THE Routing_Optimizer SHALL not modify routing weights based on fewer than 10 feedback records for any `(route, task_type)` pair, to avoid overfitting to small samples.
6. WHEN routing weights are updated, THE Routing_Optimizer SHALL log the old threshold value, the new threshold value, the `(route, task_type)` pair, and the mean rating that triggered the update.
7. IF a feedback submission references a `routing_trace_id` that does not exist in the trace store, THEN THE Feedback_Store SHALL return an error indicating the trace was not found and SHALL NOT persist the record.
8. THE Feedback_Store SHALL expose a method to export all feedback records as a JSON array; each record SHALL include at minimum `rating`, `routing_trace_id`, and `created_at`.

**Correctness properties:**
- FOR ALL feedback ratings `r`, `r` SHALL be an integer in [1, 5].
- Invariant: the number of feedback records in the store SHALL be monotonically non-decreasing after each user submission.
- FOR ALL `(route, task_type)` pairs with fewer than 10 ratings, routing weights SHALL remain unchanged.

---

### Requirement 12: Benchmarking Against Fixed-Model Baseline (Day 5)

**User Story:** As a developer, I want an automated benchmark that compares NeuroRoute against a fixed-model baseline so that I can demonstrate quantifiable routing benefit.

**Day 5 scope.**

#### Acceptance Criteria

1. THE Benchmark_Runner SHALL execute a fixed query set (minimum 20 representative queries) against both NeuroRoute and a configurable single-model baseline.
2. THE Benchmark_Runner SHALL record `latency_ms`, `estimated_cost_usd`, and `route_used` for each query in both conditions.
3. THE Benchmark_Runner SHALL compute and report: mean latency, total estimated cost, and cost-per-query for both conditions.
4. WHEN benchmark results include simulated cost data, THE Benchmark_Runner SHALL label the `estimated_cost_usd` field of every affected record and every derived cost aggregate with the prefix `[SIMULATED]` in all reports and display outputs.
5. THE Benchmark_Runner SHALL write results to a JSON file at a configurable output path.
6. WHEN the CLI command (`python -m neuroroute.benchmarking.run`) is invoked without all required arguments, THE Benchmark_Runner SHALL exit with a non-zero exit code and emit an error message indicating which arguments are missing, without executing any queries.
7. IF the output path argument is not provided, THEN THE Benchmark_Runner SHALL write the results file to the current working directory using the filename `benchmark_results.json`.

**Correctness properties:**
- FOR ALL benchmark runs on the same query set and configuration, the route distribution totals SHALL sum to the number of queries in the set.
- Invariant: `mean_latency` reported SHALL equal the arithmetic mean of individual latency values recorded (within floating-point tolerance).

---

### Requirement 13: Explainable Routing Traces (All days)

**User Story:** As a developer or operator, I want a full routing trace for every request so that I can audit and debug routing decisions.

**All days (trace structure available Day 1; full fields populated incrementally).**

#### Acceptance Criteria

1. THE API_Server SHALL create a `Routing_Trace` record for every request before invoking any downstream component.
2. THE `Routing_Trace` SHALL be an immutable record once written; subsequent pipeline stages SHALL append values only to fields designated as appendable in the trace schema (such as `escalation_steps`) rather than modifying any field that has already been set.
3. WHEN a request completes successfully, THE `Routing_Trace` SHALL contain all of the following fields with non-null values: `routing_trace_id`, `query` (truncated to 500 characters), `query_profile`, `route_decision`, `provider_id`, `response_text` (truncated to 1000 characters), `latency_ms`, `confidence_score` (a decimal in the range 0.0 to 1.0 inclusive), `escalation_steps` (a list of zero or more step records), and `created_at`.
4. IF a request fails before completion (including provider errors, timeouts, or pipeline exceptions), THEN THE API_Server SHALL persist a `Routing_Trace` record containing all fields that were populated at the point of failure, with unpopulated fields set to null, and SHALL set a `failed` boolean field to `true` in the trace record.
5. WHERE the persistence feature is enabled, THE API_Server SHALL persist `Routing_Trace` records to the configured SQLite database.
6. WHERE the persistence feature is enabled, THE API_Server SHALL expose a `GET /traces/{routing_trace_id}` endpoint that returns all populated fields of the matching trace record serialized as a JSON object; IF no trace record exists for the given `routing_trace_id`, THEN THE API_Server SHALL return HTTP 404 with an error response indicating the resource was not found.
7. WHEN `query` exceeds 500 characters, THE API_Server SHALL store only the first 500 characters and SHALL set `query_truncated` to `true` in the trace record; WHEN `response_text` exceeds 1000 characters, THE API_Server SHALL store only the first 1000 characters and SHALL set `response_text_truncated` to `true` in the trace record.

**Correctness properties:**
- FOR ALL trace records, `routing_trace_id` SHALL be a valid UUID v4 string.
- Round-trip property: a `Routing_Trace` serialized to JSON and deserialized SHALL equal the original object.
- Invariant: `created_at` values across all trace records SHALL be monotonically non-decreasing with insertion order.

---

### Requirement 14: Analytics Dashboard (Day 6)

**User Story:** As an operator, I want an analytics dashboard so that I can monitor routing distributions, costs, latency trends, and feedback scores in a single view.

**Day 6 scope.**

#### Acceptance Criteria

1. THE Analytics_Dashboard SHALL display a route distribution chart showing the count of requests per route for a user-selectable time window, where the selectable options are: last 1 hour, last 24 hours, last 7 days, and last 30 days.
2. THE Analytics_Dashboard SHALL display cumulative `estimated_cost_usd` aggregated per hour on a time-series axis, clearly labeled `[SIMULATED]` when Mock_Provider data is included.
3. THE Analytics_Dashboard SHALL display a latency distribution histogram with a user-configurable bucket size in milliseconds, defaulting to 100 ms, with a valid range of 10 ms to 10,000 ms.
4. THE Analytics_Dashboard SHALL display mean feedback score per `(route, task_type)` pair in a table that is sortable by any column, defaulting to descending order by mean feedback score.
5. WHEN no data exists for the selected time window, THE Analytics_Dashboard SHALL display a "No data available" message rather than an error.
6. THE Analytics_Dashboard SHALL refresh data at most every 30 seconds to avoid overloading the SQLite database.

---

### Requirement 15: Unit Testing (All days)

**User Story:** As a developer, I want comprehensive unit tests for every module so that regressions are caught immediately.

#### Acceptance Criteria

1. THE test suite SHALL include unit tests for the `Heuristic_Analyzer`, `Routing_Engine`, `Mock_Provider`, `Provider_Registry`, `GET /health`, and `POST /chat` modules, where `Heuristic_Analyzer.analyze` is tested with `complexity_score` output values in the range [0.0, 1.0], and `Routing_Engine.decide` is tested across all three routing bands: low complexity (score < 0.35), medium complexity (0.35 ≤ score < 0.70), and high complexity (score ≥ 0.70).
2. THE test suite SHALL achieve at least 80% line coverage for all Day 1 modules, measured by `pytest-cov`.
3. WHEN any unit test fails, THE CI step (or local `pytest` run) SHALL exit with a non-zero code.
4. THE test suite SHALL use `pytest` as the test runner; test files SHALL be located in a `tests/` directory mirroring the `neuroroute/` package structure.
5. THE test suite SHALL not make network calls; all external dependencies SHALL be mocked or replaced with test doubles.
6. THE test suite SHALL use `hypothesis` as the property-based testing library with a minimum of 50 examples per property, covering: `Heuristic_Analyzer.analyze` determinism (identical inputs produce identical `complexity_score` outputs), `Heuristic_Analyzer.analyze` score bounds (`complexity_score` is always in [0.0, 1.0]), `Routing_Engine.decide` route selection correctness for each of the three complexity bands, `Chat_Response.token_usage.total_tokens` additivity (`prompt_tokens` + `completion_tokens` = `total_tokens`), and `ProviderResponse` round-trip JSON serialization (serialize then deserialize produces a value equal to the original).

**Correctness properties covered by Day 1 tests (minimum):**
- `Heuristic_Analyzer.analyze` determinism property.
- `Heuristic_Analyzer.analyze` complexity score bounds property.
- `Routing_Engine.decide` route selection correctness for all three `complexity_score` bands.
- `Chat_Response.token_usage.total_tokens` additivity property.
- `ProviderResponse` round-trip JSON serialization property.

---

## Implementation Milestones

### Day 1 — Foundation
- Project directory structure created.
- `GET /health` endpoint live and returning correct JSON.
- `Heuristic_Analyzer` implemented and unit-tested.
- `Routing_Engine` with Quick/Balanced/Reasoning logic implemented and unit-tested.
- `Mock_Provider` and `Provider_Registry` implemented and unit-tested.
- `POST /chat` endpoint live and returning correct JSON.
- Basic Streamlit interface renders chat form and displays responses.
- All Day 1 unit tests passing with ≥ 80% line coverage.
- **No ML training. No paid API calls.**

### Day 2 — ML Classifier + Real Providers
- `ML_Classifier` (TF-IDF + Logistic Regression) implemented, trained on a labeled dataset, and replacing `Heuristic_Analyzer`.
- At least one real LLM provider (e.g., OpenAI-compatible API) registered in `Provider_Registry`.
- End-to-end `POST /chat` verified with real provider.

### Day 3 — Verification + Tracking
- `Response_Verifier` with confidence-based escalation implemented and tested.
- `Cost_Tracker` writing to SQLite implemented and tested.
- `GET /traces/{routing_trace_id}` endpoint live.
- Routing traces persisted to SQLite.

### Day 4 — Optional Routes + Code/RAG
- `code` route implemented with a code-specialized prompt template.
- `rag` route skeleton implemented (retrieval stub acceptable).
- Streamlit UI updated to show escalation steps.

### Day 5 — Feedback + Benchmarking
- Feedback submission endpoint live.
- `Routing_Optimizer` threshold adjustment logic implemented.
- `Benchmark_Runner` producing JSON report against fixed baseline.

### Day 6 — Analytics Dashboard + Polish
- Full analytics dashboard live in Streamlit (route distribution, cost, latency, feedback).
- README finalized with setup, run, and test instructions.
- All simulated metrics labeled `[SIMULATED]`.
- Final demo-ready state.
