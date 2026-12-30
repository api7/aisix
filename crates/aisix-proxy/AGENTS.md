# aisix-proxy

## Response-body streams and spawned tasks must re-attach the request span

The request span opened by `request_id::ensure_request_id` is what joins every log
line a request emits back to the `x-aisix-request-id` the caller was handed.

Two places fall outside it, and neither errors when missed — the logs are just
silently uncorrelated, which reads exactly like working code:

- **Streamed response bodies.** Hyper polls the generator after the middleware has
  returned. Wrap it in `request_id::in_request_span(…)` **from the handler's
  stack** (it captures `Span::current()`, so calling it elsewhere attaches a no-op
  span). Every `async_stream::stream!` returned as a body needs this.
- **Detached tasks.** Anything reached via `tokio::spawn` or axum's
  `WebSocketUpgrade::on_upgrade` inherits nothing; attach the span to the future
  with `.instrument()` (see `realtime::realtime`).

Do not hold a span guard across an await to work around this — it leaks the span
onto whatever the executor runs next on that thread.

A `text/event-stream` body needs a second wrapper for the same reason — nothing
errors when it is missed. Pass it through `sse_keepalive::with_heartbeat(…,
sse_keepalive::interval())` (or, on an axum `Sse`, `keep_alive` with that
interval) so a model that is slow to its first token doesn't look like an
abandoned connection to a proxy in front. A response in Gemini's format takes
`with_gemini_heartbeat` / `gemini::Wire::keep_alive` instead: Google's SDKs fail
the stream on a comment line. Only for SSE: the same wrapper on an
opaque binary passthrough (audio, images) corrupts it.

## Turning a buffered relay into a streamed one moves four things, not one

Swapping `resp.bytes()` for `resp.bytes_stream()` is the visible part of the
change and the least of it. The handler now returns while the response is still
being delivered, so three request-scoped things that used to be finished by then
are not — and a fourth rule decides whether the path may stream at all. None of
the four errors when missed:

- **The reqwest request-level timeout has to go.** `RequestBuilder::timeout`
  bounds the body read too, so it cuts a long stream off mid-response. Bound the
  connect phase with `stream_timeout::send_with_deadline` and each chunk with
  `stream_timeout::with_read_timeout_bytes`, both from the model's `stream`
  budget (`routing::effective_timeouts`).
- **The rate-limit reservation has to become a `into_stream_hold()`.** Dropping it
  at handler return releases the concurrency slot while the stream is still
  running, which is how a key capped at N serves more than N at once. The
  terminal token cost then rides `Limiter::add_tokens_post_stream` instead of
  `commit_tokens`.
- **The UsageEvent moves into the stream's Drop guard.** Counts that arrive on a
  terminal SSE event are unknown at handler return, so the guard owns the emit —
  fired at end-of-stream and on client disconnect, since SDKs routinely close on
  the terminal frame. Whatever flag says "the guard owns it" must gate the
  handler's own emit, or the request is counted twice.
- **A block- or mask-capable output guardrail holds what it has not judged.**
  Nothing may reach the caller before the chain has scanned it, or the streaming
  request is a way around the check the same request gets without it. That is
  `runs_on_output(chain) && chain.stream_output_policy().holds_back()`. A
  `BufferFull` chain keeps the buffered path. A `Window` chain streams and holds
  each window until every member that can refuse it has scanned it, through the
  shared holds rather than a relay's own: `chunk_window::ChunkWindow` where the
  relay re-encodes normalised chunks, `sse_window::FrameWindow` where it forwards
  the upstream's frames (masks spliced into them, nothing else re-serialised),
  and `stream_window::WindowHold::unmaskable` where it cannot mask at all. A
  monitor-only chain resolves to `EndOfStreamCheck` and must not hold the stream
  back — it takes the live path and scans once at
  end-of-stream via `guardrail_stream::EosOutputScan`.

Retry semantics change too, and that is intended: the retryable unit ends at the
status check, because once the first frame is on the wire there is no failing
over left to do.

An e2e that asserts the response content cannot see any of this — a buffered relay
and a streamed one return identical bytes. Assert the delivery shape instead: a
mock upstream that trickles its response, and a client read loop that
counts chunks and measures first-byte against last-byte
(`audio-stream-relay-e2e.test.ts`).

## Every guardrail call site says whether it can write a mask back

A mask is not part of a check's verdict, so a call site that only reads the
verdict releases the content with no trace. Pick one:

- The content can be rewritten: `redact::Screening::run`, or its wrappers
  `screen_request_body` (no conversation: embeddings, images, …) and
  `screen_response`. It takes the rules in priority order and stops at the
  first block; each rule reads the body as the earlier ones left it. So `whole`
  must build its text from the body it is given, never from a copy taken before
  the run, and anything derived from the body (a cache key, the upstream
  request) is derived after it. `redact::moderate_body` alone is for what a
  streaming window releases, where each rule scans on its own window.
- It cannot (a relayed body, a job, a realtime frame):
  `check_{input,output}_unmaskable_observed`, which records the mask as
  `mask_unsupported`.

Never call plain `check_{input,output}{,_observed}` on a chain from a handler.

## A guardrail-raised refusal is gated on the direction, not on `is_empty()`

`GuardrailIndex::resolve` matches on scope only — env / model / mcp_server /
api_key / team. It does not filter by `hook_point`, so a chain resolved for a
request is non-empty whenever any attachment is in scope, including one attached
on the output hook alone. Each guardrail then no-ops on the hook it is not
configured for, which makes `!chain.is_empty()` a safe gate for *running* the
checks and a wrong gate for *refusing*: a refusal the proxy raises itself —
`unscannable_body`, and anything else the code decides rather than a verdict —
is only justified when something would have read that side of the exchange.

Gate the refusal on `Guardrail::refuses_unevaluable_input(&chain)` for a
request-side one and `refuses_unevaluable_output(&chain)` for a response-side
one. Those fold two conditions per member — the member reads that side, and its
failure policy is fail-closed, which a monitor row's never is — and a chain is
`any` over its members. Both
halves must hold on the same member, which is why there is a combined predicate
rather than two you could `&&` together: a chain of [output-only fail-closed,
input-only fail-open] reads the request and contains a fail-closed row, yet
nothing in it justifies refusing a request.

The failure policy is per hook: the row's `fail_open` governs the input hook,
and each remote kind's own `<Kind>Config::output_fail_open` governs the output
hook. `keyword` and `pii` have no `output_fail_open` — they never call out — so
their row-level `fail_open` governs both of their hooks.

`/mcp` is the sharp case for the direction half: it resolves one chain and uses
it in both directions, so an input-only row reaches the output arm and vice
versa. Note also that `hook_point` defaults to `both` and `fail_open` to
`false`, so this only bites a deployment that set one of them explicitly.

Not gated by these predicates: the refusals that need a held-back stream.
`output_buffer_exceeded` has its own knob — each holding member's
`on_buffer_exceeded`, folded by `StreamOutputPolicy::stricter` (fail-open only
when every holding member says so) — and every route honours it: past the cap,
what was held is released unscanned, the rest streams without an output scan,
and the request records `guardrail_bypassed_reason: output_buffer_exceeded`.
`mask_writeback_failed` and `unscannable_body` on a buffered SSE body are not
governed by `fail_open`, deliberately: honouring it there would mean releasing
already-buffered bytes that were never scanned — a different decision, and
one nobody has taken.

## The bypass reason rides the audit log, and every emitter must set it

`usage_events.guardrail_bypassed_reason` is the record that a guardrail on
this request did not evaluate and its failure policy let the request past
it. Its failure mode is silent in both directions: the caller gets a normal
200, and an emitter that leaves the field at its `String::default()`
reports "nothing was bypassed" for a request that was — indistinguishable
from a screened one.

It is not mutually exclusive with `guardrail_blocked`, and must not be
suppressed when that is set. A chain can fail open on one member and be
refused by another, and an input hook can fail open on a prompt the
provider already answered before the output hook refused it. Both are
requests where something really did go unscreened, and the second is the
more compliance-relevant of the two — `chat.rs` has always carried the
input bypass onto the billed-then-blocked event through `UpstreamCharge`.
"Reached a provider unscreened" is the two fields read together, never this
one alone.

Every emitter reads it from the request's `GuardrailAuditLog` with
`usage_attr::bypass_reason(audit)` rather than having it threaded per handler,
and sets it on every attempt, not only the terminal one: every attempt of a
request that failed open went upstream unscreened. `chat.rs` still threads its own
copy because its per-attempt and ensemble sub-call emitters are handed the value
captured earlier in the request, which a request-scoped snapshot cannot express;
the two agree by construction.

Two rules follow, and both are enforced mechanically rather than by review:

- A new `UsageEvent` literal in this crate sets the field — and
  `applied_guardrails` and `guardrail_monitor_hits`, which ride the same log
  (`usage_attr::applied_guardrails(audit)`,
  `usage_attr::terminal_monitor_hits(terminal, audit)`) — or carries a
  `NO-GUARDRAIL-CHAIN: <why>` comment saying no chain was ever resolved
  (`usage_attr`'s `every_usage_event_this_crate_builds_answers_the_guardrail_questions`
  parses the crate's own source for them).
- A pass-through the proxy performs on a body it could not scan is recorded
  with `GuardrailChain::record_unevaluable_{input,output}_bypass`, never
  `record_bypass` directly. That pass has two causes and only one is a
  bypass: a chain whose readers of that side are all fail-open let an
  unscreened request through, while a chain where nothing reads that side
  never offered to screen it. Tagging the second would fire the field on
  requests that were never going to be screened, which breaks the negative
  answer just as thoroughly as dropping the first.

What the checks FOUND — enforced hits, monitor hits,
`redacted_entity_counts`, scores — is request-scoped the other way round: the
checks ran once, so the request's terminal event carries it and a superseded
attempt or a non-terminal ensemble row never does. A failed or cancelled
request reads all of it off the log, because the values a check returned are
gone with the dispatch frame: an emitter calls
`usage_attr::report_findings` on the event it built. A cancelled request has no
emitter of its own, so resolve every chain through
`ProxyState::resolve_guardrails` (or `resolve_output_guardrails`), which notes
the log for its row, never through `guardrail_index` directly.

Deliberately not recorded, so the next person does not read the gated
unscannable sites as the full set: the places that scan a mangled copy
unconditionally, with no failure policy involved. `jobs::scan_output_blob`
scans `String::from_utf8_lossy` of a batch or fine-tuning response and, where
the verdict lets it through, relays the original bytes whatever the row's
failure policy says; `passthrough_route` scans the lossy text of a body that
is neither JSON nor in a coding it decodes. Neither consults `refuses_unevaluable_*`, so a fail-CLOSED row does not refuse there
either — not something telemetry can paper over, and making them refuse is a
behaviour change rather than an observability one. Tagging them instead
would fire the field on every job response and every passthrough body, which
destroys the negative answer just as thoroughly.
Note that `record_unevaluable_*` is the wrong helper at such a site: its
predicate assumes the fail-closed case was already refused, so at a site that
never refuses it would silently drop exactly the case worth reporting.

The multipart `prompt` on `audio.rs` and `images_edits.rs` is not in that set:
both call `dispatch::require_utf8_prompt_fields` after model resolution and
before the chain runs, so an undecodable `prompt` part is answered 400 and the
`filter_map` in their scan builders cannot be reached by one. Audio's
transcript output scan is a separate site and is gated rather than dropped:
`transcription_output_text` reports whether the plain-text fallback (`text` /
`srt` / `vtt`) had to decode lossily, and its caller runs the same gate as
`/mcp`'s tool-result arm — refuse under `refuses_unevaluable_output`, record
the bypass otherwise. Those two are the crate's only `refuses_unevaluable_output`
call sites: `/v1/messages` and the token-counting endpoints gate the input side
with the mirror predicate, and their response-side `unscannable_body` arms are
the held-back-stream ones listed above as deliberately ungated. Audio differs
from `/mcp` in still scanning the lossy text when it does not refuse, because a
transcript is prose the caller reads: only the bytes `from_utf8_lossy` replaced
go unread. The flag it gates on reports a failed decode, not scan coverage — a
JSON body with no transcript field scans nothing and reports no bypass, the same
as the empty transcript a silent recording returns.

Values come from the guardrail kind's own `bypass_tag()` — the same bounded
vocabulary `GuardrailVerdict::block_unavailable` carries, so one outage reads
the same whichever way the row is configured — plus `unscannable_body` for
the proxy-raised pass. The audit log clamps whatever it is given through
`bounded_failure_tag`, because the value lands on an unsanitized metric
label and on a wire field the control plane stores with a bounded length.

## Every terminal path emits the access log — including the ones that give up early

The access log and `request_metrics::record` are emitted by the handler, at
the end of dispatch, because that is the only place that knows the provider, model
and token counts. A path that returns before reaching that tail therefore logs
nothing, and nothing errors: the caller gets a correct status while the gateway
keeps no record of the request, which is indistinguishable from the request never
arriving.

Every line goes through `attribution::emit_access_log` (or
`emit_access_log_spanning_body`), never `AccessLog::emit` directly: the line
carries the request and response body sizes, which the telemetry middleware
counts at its outermost layer and only knows once the response body is done
with, so the cell holds the line and the middleware's guard writes it then. The
cell also fills a line that carries no token counts from the request's terminal
usage event (`attribution::note_terminal_event`), so a handler need not thread
the counts into its line. A line emitted directly is written without either
size or those counts, and nothing errors.

One exception, and it is the whole of it: a streamed response's line — and
its request metrics — are not the handler's to write. Its tail runs when the
head goes out, which is not when the request ends — so it parks the line on the
attribution cell (`attribution::PendingAccessLog`), together with its
`request_metrics::PendingRequestMetrics` instead of calling
`request_metrics::record` (`defer_access_log` takes both), and both are
completed in
`usage_attr::emit_usage` with the request's terminal usage event, whichever of
the stream's endings produced it. That is what makes the line and the row agree
on `status_code`, `error_class` and the error message by construction, and puts the
request families on the same status; writing either at the tail instead would
report every abandoned stream as a `200` beside its own `499` row. Two consequences for a new streaming family: park
the line whenever the response is a stream (a "telemetry already emitted" flag
is not the same predicate — chat's buffered ensemble sets one), and make sure
the stream really does emit a terminal usage event, because that emit is now
the only thing that writes the line.

Two shapes give up early, and both must answer through
`reject::reject_before_dispatch` (it renders the envelope *and* emits the
telemetry, so the two can't drift apart):

- **Middleware short-circuits** — anything that returns instead of calling
  `next.run(request)` (see `enforce_request_body_limit`). These run ahead of
  authentication, so they pass `api_key_id: None`.
- **Extractor rejections a handler unwraps at its top** — the
  `Result<Json<T>, JsonRejection>` / `Result<Bytes, BytesRejection>` parameters.
  Auth already ran here, so pass the key id.

Authentication denials are the one early exit that writes its own line: the
`AuthenticatedKey` extractor emits it, and records the request metrics, on
every `Err` it returns, so a handler must not emit again for an auth failure (`AnthropicAuth` re-renders the error,
it does not log it). A surface that authenticates without the extractor
(`/v1/realtime`, passthrough routes) writes its line in its own error arm.

A route that answers without dispatching at all — `/v1/models`, the A2A
agent card, the OAuth discovery documents, the unrouted-path 404, the router's
405 (`method_not_allowed_fallback`, which must stay the last call before the
layers or later routes miss it) — writes its line through
`reject::emit_unrouted_access_log`. `/livez` and `/readyz` deliberately write
none: they are platform probes, not client traffic.

A handler that instead wraps its whole dispatch and logs the wrapper's status
(`/mcp`, `/a2a`, `/passthrough`, `/v1/videos`, `/v1/files`) is already covered —
don't add a second emit to those, or the request logs twice.

Emit the request metrics through `request_metrics::record` (or, for a stream,
the parked `PendingRequestMetrics`) and nothing else. It
writes the legacy `aisix_requests_total` and the detailed `aisix_proxy_*` /
`aisix_llm_*` families from one call, so calling `Metrics::record_request`
directly silently produces a request that exists in one family and not the
others.

There is a third shape, and it reaches no tail at all: a caller that hangs up
before the response head is written. axum drops the handler future, so the
access log, the metrics and the usage events are all continuation code that
never runs — and nothing errors, exactly as above. `ClientCancelGuard` writes
the line, the cancel counter and the usage events from `Drop` instead
(`cancel.rs`). What that costs everyone else is a
standing rule: anything a cancelled request must report has to be published to
the request's attribution cell (`attribution.rs`) at a chokepoint the handlers
already pass through — never held only in a handler local. A value kept in a
local is correct on every path except the one nobody tests, and the symptom is a
missing row rather than an error.

That guard's lifetime does not end when the handler returns: it rides the
response body (`TelemetryBody`), because a streaming family's own terminal
emitter is built inside its `async_stream!` generator and so does not exist
until the body's first poll — a body dropped before that emits nothing
anywhere. Two rules follow for anything that touches the middleware's response
handling. Keep the body's first poll observable: wrapping it in a combinator
that hides `poll_frame` (`map_frame` sees only delivered frames, not the poll
that returned `Pending`) hands every delivered stream a second, contradicting
`499` row. And keep the body's drop inside the request's attribution scope
(`attribution::sync_scope`): two families build their emitter outside the
generator, so it fires on an unpolled drop, and that scope is the only reason
the guard can see that it already spoke.

## A passthrough route records an identified protocol with the typed endpoint's code

`passthrough_route.rs` relays bytes verbatim (only the gateway's own
markers are removed or resolved first), but it *identifies* the
protocol of the exchange and records it as the typed endpoint would. The answer
goes to that endpoint's own code, never to a reader of the route's: buffered to
its `read_relayed_answer`, streamed to its `token_estimate::StreamReader`. What
comes back (`token_estimate::AnswerRecord`) is the usage, the token-limit
charge, the estimate of counts the upstream left out, the response id, the
served model, the finish reason and the service tier. So a fix to a typed
endpoint reaches passthrough by itself as long as it lands in the function both
share; a new field the typed event reads off the answer belongs in
`AnswerRecord`; a new protocol needs one dispatch arm. Observations that are
not parsed from the body still need setting on `RouteTelemetry` by hand.

Never guess a protocol from a usage object's field names: a token field's
meaning depends on the protocol that produced it (`cache_read_input_tokens`
is additive beside Anthropic's `input_tokens` and a subset of an agent
backend's whole-input `prompt_tokens`), so a reader keyed on field names
mis-bills one of them. A shape no typed endpoint serves needs an adapter that
states which counters are subsets and which are additive.

Estimate only an answer that is the request's own protocol: not a non-2xx one,
one the upstream compressed anyway, an in-band error, or a body no envelope
identifies. And once the upstream has answered, a failure or a refusal goes
through `RouteTelemetry::fail_answered`, not `RouteError`: the upstream may
have billed, and `RouteError`'s event names no model, usage or provider key.

Guardrail text and capture are the exception, and deliberately wider than
the typed scans: the relay forwards every field, so they read every decoded
string value except known-opaque slots. Do not swap them for a typed parse
of the request — that narrows what the guardrail sees.

Two rules bound the extraction:

- An opaque (`Raw`) body is never mined for meaning beyond the request's
  top-level `model`, which is recorded as `requested_model`. Opaque responses
  are not probed for usage, buffered or streamed — a caller-shaped body must
  not be able to mint tokens — with two exceptions: a flat token report on a
  frame the server itself labelled one (`event: token_usage`), and, behind a
  JSON request, a buffered JSON answer's top-level `usage` in OpenAI's
  spelling (`prompt_tokens`, `completion_tokens`, `total_tokens`), read by the
  chat parser. Only that spelling, because its counters have one accounting;
  `input_tokens` / `output_tokens` mean different things in different
  protocols, so they record nothing.
- Usage accumulates field-wise max across frames, never last-wins: one
  stream reports it in pieces (Anthropic's `message_start` carries the input
  and cache counters, its `message_delta` only the output ones), so an
  assignment truncates whatever arrived earlier.

## A new proxy route has to be declared in four places

Adding a `.route(…)` in `build_router` is not enough, and nothing fails loudly
if you stop there:

1. `normalize_endpoint_label` — an unlisted path collapses to `"other"`, so the
   route is invisible per-endpoint in every request series.
2. `request_metrics::LLM_ENDPOINTS` — decides whether the route counts as model
   inference. Unlisted means proxy-only, which is the safe default but a silent
   one.
3. The `ROUTES` table in `request_metrics`' tests — the only thing that makes
   (1) and (2) fail loudly. It is a hand-maintained list of every route; a route
   missing from it is a route the tests cannot check.
4. The route table in `tests/e2e/src/cases/metric-endpoint-parity-e2e.test.ts`
   — see the next section.

## Every client-facing route emits every per-request metric family

A per-request family — the request families, `aisix_request_e2e_latency_seconds`,
the TTFT pair, the token families, `aisix_deployment_*`,
`aisix_ratelimit_remaining_*` — is emitted on every client-facing proxy route,
unless the quantity it measures does not exist there (no stream, no time to
first token; no model call, no deployment). A route that skips a family for
any other reason is a bug, however it is labelled.

Record through the shared emit, never per handler:
`request_metrics::record` / `record_in_tier` / `PendingRequestMetrics` for the
request families and the `downstream` end-to-end side; `usage_attr::emit_usage`
for the `upstream` side; `request_metrics::record_usage` for tokens;
`RoutingTelemetry::record` (or `record_deployment` outside a routing loop) for
deployments; `quota::enforce` (`quota::enforce_uncounted` for a token count,
which no rate limit applies to) for the remaining-quota gauges.

`metric-endpoint-parity-e2e.test.ts` holds one row per route with the families
it must emit; a new route, or a family a route cannot have, is declared there.

Every request-metric emit states what ended the request. `request_metrics::record` and its siblings take an `ErrorSource` so a new path cannot leave it out; give it the failure, never the status code: `attempt::error_source(&err)` for a typed error, `error_source_of_class` for a stream's terminal class, `answered_error_source` for a response a handler answers with itself, `relayed_error_source` for an upstream's response relayed as sent, and `attribution::rendered_error_source` where only a rendered response survives (note the source first with `note_error_source` if no usage event names it). A new class an upstream's failure reports goes into `UPSTREAM_ERROR_CLASSES`; anything unlisted reads as the gateway's. A local refusal rewritten as `BridgeError::UpstreamStatus` reads as the upstream's, so keep the `ProxyError` (ensemble members and judges are the known exception).

## A per-model gate must say whether it binds the requested entry or each target

`resolve_attempt_models` expands a routing model into targets, so `model_entry` /
`virtual_entry` is the group, which carries none of a member's config. A gate
written against it silently never runs for group traffic, and nothing errors —
requests keep succeeding on a target that should have been excluded.

The default is that a per-model gate binds each target. Anything an operator
configures ON a model — rate limits, `allowed_cidrs`, cooldown, health, timeouts —
is a statement about that model, and reaching it through a group must not strip it.
The only deliberately entry-scoped gate is the group's own copy of any of the
above. Anything else that only checks `model_entry` / `virtual_entry` is a bug.

Guardrail attachment is the one deliberate exception, and the ensemble member
gates are deliberate TODOs; both are stated in the root `CLAUDE.md` under "Model
Kinds Stay in Lockstep" (the guardrail-attachment and `ensemble` bullets).

Two shapes, both already implemented — copy the nearest one:

- **Filter the candidate set** (static per-caller predicates like `allowed_cidrs`):
  drop ineligible targets in `routing::resolve_attempt_models` *before* the strategy
  picks, so `max_fallbacks` budgets attempts across reachable targets and a
  metric-based strategy ranks only those. Empty result → the gate's own error.
  Do not fold these into `filter_attempt_models`: its
  `when_all_unavailable: try_anyway` policy hands back the unfiltered list, which
  would defeat an allowlist. See `routing::targets_allowed_for_ip`.
- **Check per attempt** (dynamic/stateful gates like a rate-limit reservation):
  resolve from the attempt model *inside* the dispatch loop, in each loop that
  walks targets — chat, messages and responses keep their own, and
  `routing::dispatch_with_failover` serves the single-shot family (completions,
  embeddings, rerank, images, audio, video submits) — and in both the
  streaming and non-streaming branches; skip the target and continue rather than
  failing the whole request. See `quota::TargetGate`, the one per-attempt
  rate-limit gate every target-walking loop calls — it also carries the
  non-double-charge rule (`None` for non-routing dispatch, whose model layers the
  pre-dispatch `quota::enforce*` already reserved) and the per-layer counting
  contract.

Those four loops read every group-level knob — `retry_on_429`,
`fallback_on_statuses`, the group retries and timeouts, the per-target
`RoutingParent` — off `dispatch_plan::DispatchPlan`, never off the addressed
entry: under a semantic router whose target is a model group, the group
supplies them, and an entry read silently drops them.

Whichever shape, the group's own gate stays enforced pre-dispatch — the two tiers
are additive, not either/or — and a caller-visible rejection must keep the
direct-model envelope (`ModelIpRestricted` names no model and no CIDR), so a group
never becomes a probe for which members exist.

## `request_id` is caller-controlled input, not a gateway-minted UUID

A caller can supply the request id via a configured inbound header, and
`request_id::ensure_request_id` adopts it verbatim, so every
`ClientContext.request_id` / `RequestId` value downstream may be a string the
caller chose. It is only guaranteed to be a bounded run of visible ASCII
(`request_id::is_acceptable`) — not a UUID, and not unique: nothing stops two
requests carrying the same id, so an id is a grouping key, never an identity.

New code that consumes it must therefore treat it as untrusted: escape it for the
sink rather than interpolating it raw (a URL, a file path, a shell argument, a log
format that isn't structured). Never make it a Prometheus label — unbounded
cardinality straight from the caller. The existing sinks are already safe and show
the shape: an OTLP span attribute, an HTTP header value, a `tracing` field, a
parameterised SQL bind.

`is_acceptable` is half of a cross-repo contract with cp-api's `validRequestID`
(AISIX-Cloud `internal/dpmgr/api/telemetry.go`): tightening this side alone
silently strands ids, and tightening the control-plane side alone silently drops the request
from billing and /logs while the caller still gets a 200 carrying the id. Change
both or neither.

## An upstream call reports itself to the request's telemetry, by hand

Three request-scoped observations are fed from the point an upstream is
called, and a call site that skips them reports nothing wrong — the field is
just absent or off, which reads like a quiet upstream:

- **Response headers.** Every upstream HTTP response that answers an attempt —
  success or failure — goes through `aisix_gateway::tap_upstream_response`
  as soon as its head is in hand (`stream_timeout::send_with_deadline` and the
  provider bridges already do; SDKs register the head and body separately). That is
  the only source of an exporter's `upstream_response_headers` and of the
  `provider_request_id` a failed attempt or a token count records.
- **Upstream wait.** `gateway_overhead_ms` subtracts the time the request
  spent inside attempt windows. `RoutingTelemetry::begin_attempt` / `record`
  open and close them; a surface that dispatches without it calls
  `attribution::note_upstream_wait_begin` / `note_upstream_wait_end`, and
  every stream that stamps `upstream_ttft_ms` also calls
  `attribution::note_upstream_first_frame` at that point.
- **Streamed output parts.** The structured output an exporter reports is read
  off the client-facing SSE bytes by the telemetry middleware
  (`capture_streamed_output`, keyed on the route), so a new streaming family
  that carries an assistant turn has to be added there; a buffered answer
  attaches its parts at its own `CapturedContent` site with
  `aisix_obs::OutputCollector::from_body` over the JSON the caller receives.
- **A model call the gateway makes on a request's behalf** (semantic routing,
  the semantic cache, guardrail embeddings) runs inside `attribution::detached`
  and records itself with `attribution::begin_internal_call`, held across the
  upstream await. That record is its only usage event — `emit_usage` emits it
  as a child beside the terminal row — so a new internal call that skips it is
  unbilled. A call outside a request scope (the realtime session) has no
  parent to attach to and records nothing.

## Every upstream credential a request spends passes the provider-key budget

A `provider_key` budget caps one upstream credential, so it is judged where the
credential is chosen, not once per request: `budget::BudgetGate::check_model` /
`check_provider_key` against the provider key the attempt will actually use.
`routing::resolve_attempt_models` covers every route that goes through it (it
filters group targets beside the client-IP allowlist and refuses a direct
model); the paths that resolve a provider key on their own — semantic
`select_eligible`, the ensemble member and streaming-judge calls, realtime,
`inject` passthrough routes, the files/batches/fine-tuning and video follow-up
routes — each call the gate themselves. A new path that resolves a provider key
for a client request must do the same. Gateway-internal calls (health checks,
the semantic-routing and guardrail embedders) and MCP / A2A do not spend a
provider key's budget.

## A Failure Row Carries Both Bodies Under Full Content

With any exporter at `content_mode: full`, every usage event with a status of 400 or above or an `error_class` exports the request body and that attempt's own response body, whichever endpoint and status it is. `usage_attr::emit_usage` fills them in, so a family cannot opt out by what it passes; it can only starve the fill. This applies to every new or changed route.

- **Note the request body before its first possible failure** with `usage_attr::note_failure_request`, and again after a guardrail masks it, in the representation the route's success path captures. A guardrail block returns before the mask runs: mask there too, so a blocked row never exports what the success path would have hidden. `usage_attr::note_client_error` holds the error body the terminal row reports when no upstream answered; a route that does not answer with the OpenAI envelope uses `note_client_error_body`.
- **Read registered responses with `upstream_body`, `upstream_json`, `upstream_body_stream`, or `read_body_capped`.** They keep the bytes the route consumed, including a prefix before a failed read. A streaming body keeps the capture of its own attempt even after the response head is committed. Register model and agent responses only. Credential exchanges and other internal HTTP traffic use their own readers without registration. Under `metadata_only` there is no body copy or extra read.
- **Use `upstream_sse_stream` before settling the attempt when the route has selected its SSE parser.** It can recognize a stream with a missing or incorrect content type while preserving the attempt's capture. Failed stream export keeps complete frames and can skip oversize ones.
- **Call `ProxyState::resolve_output_guardrails` before reading a response the chain screens.** Input-only paths call `ProxyState::resolve_guardrails`. A surface that also screens non-2xx bodies captures them once the scan allows them. The route supplies the content it normally exports after screening or the gateway's actual rejection.

Every failure row also names the failure in `error_message`, at any `content_mode`, whoever wrote the text. A typed error goes through `attempt::gateway_error_message`. A non-2xx relayed as sent has no typed error: keep at most `MAX_RELAYED_ERROR_DETAIL_BYTES` of a body the route holds or relays anyway, without holding the relay for it, and build the row's fields with `attempt::relayed_failure`. A guardrail refusal stays `guardrail_block_message`: the message and the guardrail's name, never what it matched.

`usage_attr::emit_usage` guarantees a failure row a non-empty `error_message`, and `AccessLog` gives a line with a status of 400 or above a non-empty `error`, both with `request_failed_message`. That wording is the backstop for a failure nobody anticipated, not a way to name one: a route that can say why writes it at the source. A row with a status of 400 or above that a route answers itself, like a 501 for a provider lacking the capability, sets `error_class` too, since the access log reads the row's failure only through it.

**None of this changes what a caller is sent.** `BridgeError::UpstreamStatus.message` decides that (blank falls back to the status and reason phrase), so wording for logs and rows belongs in the variant's `Display` (`with_body_read_error`) and never in that field; a stream's error frame takes `stream_frame_message`, never `Display`. A row on a `499` has no error body: the caller left, so nothing was sent to report.
