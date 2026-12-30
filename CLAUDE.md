# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes.

## 1. Think Before Coding

Surface assumptions and tradeoffs.

- Make routine judgment calls yourself and state the assumptions they rest on; ask only when different readings would lead to materially different work.
- If a simpler approach exists, say so. Push back when warranted.

**Scope a customer-driven issue from the requester's quoted words, not from the rest of the body.** These issues are filed in `api7/AISIX-Cloud` (a gateway change is routinely one half of a cross-repo issue) and are drafted with AI help, which only ever expands the ask, so working from the body as written over-delivers by default — that is the failure this rule exists to prevent, not a description of what to do.

- **This applies to genuinely new features only.** An issue that finds a capability missing from something the product already ships — an existing endpoint, conversion or protocol path that refuses, drops or mishandles input LiteLLM handles on the same path — is a bug and is scoped like one: the requester's words locate the gap, they do not bound the fix. Audit that whole area against LiteLLM (sibling paths, both conversion directions) and close every gap in the same effort, as with any bug fix. A deliberate divergence from LiteLLM still needs an explicit decision before it is implemented.
- Find the quoted words by content, not by heading. That repo's `feature_request.yml` collects them under 「原始需求（逐字）」, but blank issues are enabled and `gh issue create` bypasses the form, so most issues never went through it and one that imitates the template titles the section however its author chose. Read for the part that quotes the requester; only when the issue genuinely carries none, ask; never reconstruct it from the body.
- Everything else in the issue — the user story, the proposed solution, the acceptance checkboxes, the pasted industry comparison — is analysis by whoever filed it, and loses to the quoted words on conflict. Leads, not a contract. The comparison against mainstream gateways that section 7 mandates is your own, run now against upstream HEAD, never the one pasted in the issue.
- Before writing code, state three things and get them confirmed: the quoted ask, what you will build, and what you are dropping as expansion. Dropping silently is as wrong as building it. "How much of the acceptance criteria should I do?" is the wrong question — it takes the expansion as the baseline and negotiates only its volume.
- None of this weakens delivery once scope is agreed: the agreed scope still ships whole, across every surface it touches.

## 2. Simplicity First

Minimum code that solves the problem. Nothing speculative.

- No features beyond what was asked; no abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it. Would a senior engineer call it overcomplicated? Then simplify.

## 3. Surgical Changes

Touch only what you must. Clean up only your own mess.

- Don't "improve" adjacent code, comments, or formatting; don't refactor what isn't broken; match existing style, even if you'd do it differently.
- Remove imports/variables/functions your changes orphaned — but don't delete pre-existing dead code; mention it instead.
- The test: every changed line traces directly to the user's request.

## 4. Goal-Driven Execution

Define success criteria. Loop until verified.

- Turn tasks into verifiable goals: "add validation" → write tests for invalid inputs, then pass them; "fix the bug" → write a reproducing test first; "refactor X" → tests pass before and after.
- Strong criteria let you loop independently; weak criteria ("make it work") require constant clarification.

## 5. Testing Discipline

E2E tests are the highest-priority signal. Cover the real user journey. Never silence failures.

- Prioritize E2E over unit/integration when coverage is limited; design cases around the user's real path and don't skip steps.
- E2E runs the real `aisix` binary. Every external service it talks to — an AI provider, an MCP/A2A/REST upstream, an identity provider or JWKS endpoint, an observability backend, and the control plane when testing managed mode — may be a mock server that follows that service's documented protocol. Configuration comes from real etcd, or from a resources file when the feature is file-mode or works in either mode. Don't mock the gateway itself or substitute fixtures for its responses; mocking anything else needs human confirmation first.
- Never skip, disable, or `.only` a test to go green — investigate the underlying bug instead.
- Before trusting a check, name what would make it fail; if nothing would, it is not a check. A verification that cannot fail is worse than none, because it reports green and buys confidence for a premise nobody examined. The shape recurs here and it never looks wrong: an assertion on a field whose absent value equals its expected value (a plain `int` compared `!= 0` when a missing JSON key decodes to `0`, and `0` is also the only correct answer); a `toContainText` whose expected string is a substring of the text that would prove the opposite; a requiredness test that reads only the strict schema, which shows a field is required somewhere and can never show it is required only there; a `diff a b` where `a` is a symlink to `b`. The remedy is mechanical rather than clever: mutate the thing under test — delete the line, feed the value that must be rejected, remove the field from the wire — and require the check to go red before you rely on it going green.
- `cargo check --workspace --all-targets` compiles integration tests without running them. It is not a substitute for `cargo test` over the packages a change can reach, and a change to a shared schema, model, or trait reaches far more packages than it edits — `git diff --name-only` understates the blast radius by design. A suite that compiled and never executed is the same false green as the bullet above, and CI is where you will find out.
- E2E tests must be source-blind: design assertions from scenario reasonableness alone, never by reading product source to pick expected values. The test verifies the observable contract, not the implementation.
- If an E2E test fails, the default conclusion is a bug in the code, not the test. Fix the product; don't weaken the assertion, relax the expected value, change the scenario, or read the source to explain it away. Only change a failing test if a human confirms the scenario is invalid.
- If a test case itself looks wrong, flag it and ask a human — don't silently delete or rewrite it.
- To acceptance-test a branch as a container image, build it with `scripts/build-local-image.sh` (→ `aisix:local-<sha7>`): the same thin Dockerfile CI publishes through, with the binary compiled in this worktree's own `target/`.

## 6. Research Discipline

Verify against primary sources. Never guess or infer product behavior.

- Confirm details only via official documentation and source code; don't speculate or fill gaps with assumptions.
- If docs and source don't answer it, say so and ask — don't invent an answer.
- Cite the specific doc URL, file path, or commit/version for any claim about third-party behavior.

## 7. Reference Implementations Before Building

**Before implementing any feature, study how the established players did it — don't drift from the ecosystem.**

Before writing the first line of a new feature, read:

- **Mainstream AI gateway implementations** — research at least three established, mainstream AI gateways and study how each solves the problem. LiteLLM is always one of them. When in doubt about a request/response transform, read their sources for the same provider + endpoint and compare.
- **Upstream provider docs** — the authoritative spec for any endpoint: OpenAI <https://platform.openai.com/docs/api-reference>, Anthropic <https://platform.claude.com/docs/en/api>, Gemini <https://ai.google.dev/api>, DeepSeek <https://api-docs.deepseek.com>, Bedrock <https://docs.aws.amazon.com/bedrock/>.
- **Upstream SDK source** — the real contract when docs are vague (`usage` sub-fields, streaming event order, error envelopes): the official `openai-python`, `anthropic-sdk-python`, and `python-genai` (the Google Gen AI SDK) repos.

The rule:

- For any new endpoint, request transform, or response normalization, compare how at least three mainstream gateways approach it, cite one upstream-spec source, and summarize that comparison — plus where your design lands — in the design notes / PR description.
- LiteLLM is the mandatory baseline. Refresh its default branch, pin the comparison to that commit and record the commit with the comparison in the design notes, not in the PR description, and trace the affected path through its provider adapter to the serialized request or response.
- A design that diverges from LiteLLM needs a maintainer's decision before it is implemented — a justification in the PR afterwards is not enough — unless a rule in this file already requires that divergence.
- If your design diverges from how the other gateways solve it, name the divergence and justify it ("they do X but we need Y because of Z" — not "I didn't know they handled it").
- For any field, header, or status code you emit or parse, cite the upstream doc URL or SDK file/line. Don't invent names the ecosystem has already chosen.
- Refer to other products generically in shipped artifacts (code, comments, commit messages, PR descriptions) — describe the approach, not the brand. Keep brand-specific notes to internal design discussion. This repository is public: never link LiteLLM issues or PRs from commits, PR descriptions, code comments or issues here — each link is a permanent cross-reference on the upstream; describe upstream behaviour in plain words.

## 8. Independent Audit Before Merge

**Every PR pushed must be reviewed by an independent audit agent. Merge is blocked until all HIGH/MEDIUM findings are resolved or explicitly justified.**

After every `gh pr create` or force-push, spawn a fresh `general-purpose` Agent with no shared context. Brief it cold with the PR URL and the contract the PR claims to pin. Treat each angle as blocking:

- **Correctness** — does it do what the description claims? Would a real regression fail the assertions?
- **Reliability** — races, error handling, retry/timeout, propagation timing on slow CI.
- **Security** — auth/authz, input validation at boundaries, injection, header forwarding (and what's deliberately not forwarded).
- **Sensitive-info leakage** — secrets in logs/errors, internal taxonomy or upstream-provider details in user-facing fields, tokens/PII in fixtures.
- **Breaking changes** — API shape, on-disk format, wire protocol, default shifts; if breaking, is it gated/versioned?
- **E2E coverage** — the user-visible contract, not just unit happy-path; mocks tight enough that a regression on the unverified side can't sneak through.

Output HIGH/MEDIUM/LOW per finding with **concrete suggested code**, not vague "consider". **Merge gate:** every HIGH and MEDIUM is either fixed in code or explicitly justified in the PR (e.g. "feature gap, filed as #N, agreed not to block"); silent merge is not enough. For findings that surface gateway/product-behavior gaps, file separate issues and link them. Self-review misses the author's blind spots — an independent agent catches them.

## PR Batching — One PR per Session by Default

This repo is developed end-to-end by agents and no human reviewer needs small review units, so there is no reason to split an effort into several PRs. Keep one open PR per session and push follow-up and related work to it as additional commits (rule and doc riders included) instead of opening another. Split only when a fix must merge independently ahead of the batch, or when the user asks for separate delivery.

## The Advisories Gate Is Fixed Where It Goes Red

The `cargo deny (advisories)` CI job checks the root `Cargo.lock` against the RustSec database on every pull request and on `main`; a vulnerability advisory fails it (policy in `deny.toml`). Because the database moves on its own, the job can turn red on a PR that touched no dependency — fix it in that PR anyway, by updating or replacing the affected crate, rather than leaving it for someone else. An `ignore` entry in `deny.toml` needs a written `reason` naming why the advisory does not apply or cannot be fixed yet, and a maintainer's sign-off on the PR that adds it.

## A Behavior Change Is Stated in the PR Description

Release notes are assembled at release time from what the release contains, read as PR bodies rather than commit subjects, so a behavior change written nowhere but the diff never reaches users. State it plainly in the description: what changed, what an existing configuration or caller experiences after upgrading, and whether anything has to be edited.

This covers a validation that got stricter (an existing resource that no longer saves), a filter that got wider (a configured value that silently stops taking effect), a moved default, and any wire or schema reshape. Do not open a separate tracker for it — the PR body is the record.

## Handler Families Stay in Lockstep — Fix the Whole Class

The client-facing endpoint handlers come in families that share dispatch, auth, routing, telemetry, and guardrail logic — `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, the token-counting endpoints beside them (`count_tokens.rs`), plus embeddings/rerank/audio/images and the jobs surface (files/batches/fine-tuning). A bug or feature landed on one almost always applies to the others, and a gap on the unfixed siblings is silent: nothing errors, the behavior just quietly degrades.

- When you touch a per-request mechanism (a runtime metric, a limit, an auth check, a usage emission, header threading), grep the offending call/pattern across the whole crate and wire every sibling path in the same PR — both streaming and non-streaming branches — or state explicitly in the PR which sibling is deferred and why, and file the follow-up issue immediately.
- "Documented follow-up" without an issue is how gaps rot: it lives in one PR description and no one ever comes back.
- An emit function on `Metrics` with no caller is invisible to every check we run. Its methods are `pub`, so dead-code analysis never fires; unit tests call it directly and pass; the only symptom is a series that never appears in a scrape, which is indistinguishable from "no traffic yet". A metric family is shipped when an e2e asserts it in `GET /metrics` after driving real traffic — not when `Metrics` can emit it.
- Test coverage must include each wired endpoint, not just chat: an e2e that only drives `/v1/chat/completions` will stay green forever while Anthropic-SDK (`/v1/messages`) and Codex (`/v1/responses`) traffic silently misbehaves.
- Never gate the guardrail chain on having found text to scan: a `kind: custom` row's verdict can be independent of the text, so skipping the chain turns an operator's block rule into a silent allow. `crates/aisix-proxy/src/guardrail_coverage.rs` enforces it: every route `build_router` mounts must declare a `Posture`, and each `Enforced` one is driven against an unconditional-block guardrail. Only a guardrail kind may decide it needs text.
- Prefer hoisting the shared logic into one chokepoint (e.g. `resolve_attempt_models`) so the family can't drift again.

## Error Diagnostics Follow the Reader's Access

- **Gateway logs and operator-only observability.** Record enough context to locate key failures, including the phase, status and underlying cause when known. Apply existing credential redaction and content capture rules before writing diagnostics.
- **Usage Events.** Keep actionable failure reasons in `error_message`, including the failing phase, HTTP or protocol status, and concrete cause when known. Dashboard users may see the upstream address with existing credential redaction applied. Keep the length, content capture and guardrail restrictions across every Usage Event sink.
- **Downstream responses.** Give callers a safe explanation of the failure in HTTP envelopes, JSON-RPC, SSE and WebSocket errors. Keep non-sensitive details they can pass to an operator, such as error codes, request fields, guardrail names and diagnostic tags. Render gateway-generated errors from known-safe fields when the diagnostic contains sensitive details such as configured upstream connection addresses, credentials or local filesystem paths. Preserve the current protocol handling of errors actually returned by the requested upstream service.

Reuse the same typed failure across these outputs. When changing an error path, verify the client message and the detail retained in diagnostics.

## An Upstream Shape Needs a Provider That Sends It

A mock upstream that returns an unusual or malformed response proves a branch works, not that the branch should exist. This covers every part of an upstream response — error shapes, usage counts, any field. Assume the upstream follows its public API documentation; write code for a deviation only once a real provider has been observed sending it, never for a shape that only a mock or reasoning constructs. For an error shape, also read how LiteLLM and the API's main client treat it: Claude Code for the Messages API, Codex for the Responses API, the OpenAI SDK for Chat Completions. Code for a shape nobody sends never runs, and chasing every shape a mock can construct is how these paths grow redundant.

## A Request Field Is Handled by the Target Platform's Contract

Every time the gateway builds an upstream request — same protocol or translated — it handles each client field by what the target platform's documented contract defines for it:

1. **The target defines the field and the value fits its slot.** Write it as the client sent it, or map it into the same-meaning slot when the target names or places it differently. Never drop it, rewrite it, or pre-validate it on the upstream's behalf; the upstream's error reaches the client with its status and message.
2. **The target cannot represent the field or value.** Drop it silently — no log, header or metric.
3. **The value is illegal in the client's own protocol and the path cannot forward it as is.** Return a 400 that names the field.
4. **Whatever is forwarded comes back in full** — every choice, `logprobs`, `refusal`, `annotations`, the legacy `function_call`. Never billed-and-lost, and never re-dispatched after the upstream already answered (an undecodable 2xx is not retried, failed over, or counted toward cooldown).

Per-model or per-family knowledge may decide where a value is written (slot, route, field name); it may never decide whether a value is dropped, refused or changed. Per-platform contract knowledge — which fields and betas a platform takes — is allowed.

Content placement on conversion keeps no per-model table either. When the gateway converts protocols, content (text, an image, a tool result's media) goes in the slot the target protocol defines for it — a tool result's media in Gemini's `functionResponse.parts`, Anthropic's `tool_result` content, Converse's `toolResult` content. Where the target defines no slot, or the latest generation of a model family explicitly rejects the slot it defines while one shape works for every model, use that one shape for every model on that protocol (a Chat Completions `tool` message is text only, so a converted tool result's media follow its run of tool messages in one user message — `aisix_provider_openai::wire`; Qwen3-VL and Mistral Large 3, their families' latest, reject an image inside a Converse `toolResult`, so it goes beside it). An older generation that rejects the slot does not change the default: the content still goes in the protocol's slot, and the operator's setting on the model is the escape hatch (a positional `system` turn stays native although Claude Haiku 4.5 rejects it; `mid_conversation_system: as_user` folds it). Never branch on a model name or keep a capability list to choose the shape: whether a model understands the content is the upstream's answer. A platform whose model id names the publisher (Bedrock, Vertex AI) may key a protocol feature on the publisher — Converse `cachePoint` only for Claude and Nova — because that is addressing, not a capability table. Without conversion, forward the content as the client sent it.

Deliberate exceptions, each for its own reason:

- The Claude Code billing-header line is stripped from `system`: it is client billing metadata no model reads, and left in it costs the upstream's prompt cache.
- An ensemble judge's sampling parameters are the gateway's own, not the caller's.
- A single empty-string `stop` is skipped on Converse, which rejects it.
- The Responses → Chat Completions bridge drops every Responses field it does not translate (`RESPONSES_FIELDS` in `responses_bridge.rs`) rather than refusing it; only a top-level field the Responses API does not define goes into the chat request as on the chat ingress.

Two shared mechanics carry the rule across bridges. A bridge whose upstream takes tools but not the legacy `functions` / `function_call` runs the request through `aisix_gateway::tool_calls::legacy_functions_as_tools` and renders the answer back with the `LegacyFunctionCalling` it returns. A multi-choice answer is `ChatResponse::message` plus `more_choices`, and a stream keys each chunk by `ChatChunk::choice_index`; a renderer whose protocol holds one answer reads a chunk through `ChatChunk::first_choice_only`.

## Usage Converts at the Client Boundary, Never at the Telemetry One

`UsageStats` carries two disjoint cache representations with opposite arithmetic, and a cross-protocol handler must convert one for the client while leaving the UsageEvent in the upstream's own shape.

- OpenAI-shape upstreams report the prompt-cache hit as `cached_prompt_tokens`, a subset already inside `prompt_tokens`. Anthropic-shape upstreams report `cache_creation_tokens` / `cache_read_tokens` as counters on top of `prompt_tokens`. Each provider's wire fills one family and zeroes the other; never map between them inside `UsageStats`, and never add `cached_prompt_tokens` into a total (`total_tokens_with_cache` deliberately takes only the additive pair).
- The client-facing renderer converts through the projections on `UsageStats`, never by reading its fields directly. `openai_prompt_tokens` / `openai_cached_tokens` / `openai_total_tokens` and `anthropic_input_tokens` / `anthropic_cache_read_input_tokens` / `anthropic_cache_creation_input_tokens` are defined together, on the one type that carries the ambiguity, precisely so a new inbound protocol cannot pick up one direction's arithmetic and leave the other on the old semantics. They fold rather than pick a non-zero family, which is also what keeps an ensemble aggregate right — `saturating_add` can merge an OpenAI-shape member with an Anthropic-shape one, and only the additive form reports both members' cache hits. Emit a detail counter exactly when the upstream reported it — a reported `0` included — and never one it did not: a fabricated `0` reads as "the provider reported no hit" rather than "the provider doesn't report this". A field `UsageStats` has no accounting slot for needs an `Option` beside it (`OpenAiUsageDetails`) to tell the two apart.
- `total_tokens` on an OpenAI-shape response is recomputed, not echoed from the upstream. OpenAI clients decompose it as `prompt + completion`; passing through a total built under different accounting breaks that decomposition. An upstream counter we *do* understand belongs in a field of its own instead — Gemini's `thoughtsTokenCount` folds into `completion_tokens` with `reasoning_tokens` naming the subset, rather than inflating a total that no longer adds up. That fold is client-facing only: `UsageStats` keeps the folded value for every in-gateway consumer and records the amount in `reasoning_folded_into_completion`, which the UsageEvent builders subtract back out (`recorded_completion_tokens`).
- The UsageEvent does not convert. It carries the upstream's own shape, so one upstream call bills identically whichever inbound protocol addressed it — and because cp-api prices it that way: it charges `prompt_tokens - cached_prompt_tokens` at the prompt rate plus `cached_prompt_tokens` at the cache-read rate, and rejects an event whose `cached_prompt_tokens` exceeds its `prompt_tokens`. Converting on this side is a silent cost error, not a display choice.
- The UsageEvent's `total_tokens` is `UsageStats::upstream_total_tokens` and nothing else — the upstream's own total, `0` when it reported none — and `0` on a record carrying an estimated counter, which `emit_usage` enforces for every request event through `UsageEvent::drop_total_beside_estimate` (folding into the completion any reasoning that total counted beside it, which is why an emitter also copies the fill's `EstimatedCounts` onto the event), so an emitter keeps setting it from the upstream; an internal-call child bypasses `emit_usage` and estimates only when the upstream reported no total. Never feed it from `total_tokens`, a merge, or any sum built here: cp-api reads `prompt + completion + reasoning == total_tokens` as reasoning billed beside the completion, and stores the value as the upstream's total. A merge (stream frames, ensemble members) keeps it only while every contributor reported one. Every emitter that records tokens sets it, not just the chat family: one that reads a raw `usage` object takes it through `usage_attr::reported_total_tokens`, and one that sums reports (a realtime session, a batch) applies the same every-contributor rule. A bridge that fills a client-facing total from the prompt count (embeddings) leaves this at 0.
- Only a count the upstream left out is estimated; a count it reported stands, `0` included — in the record and in what the client is told. So every decoder of a provider's usage keeps presence apart from value (an `Option`, then `UsageStats::reported` / a `*_reported` flag), never `#[serde(default)] u32` compared against `0`, and the estimator takes `Option` counts. A decoder that reads a value it cannot tell apart from a gap leaves `reported` unset, and its non-zero counts still count as reported.
- A dropped counter here is invisible from the dashboard: no cache detail is indistinguishable from a provider that never cached, so nothing looks wrong while the whole prompt bills uncached.
- Prometheus does not convert either, and keeps the two families as separate counters — `aisix_llm_cached_input_tokens_total` for the subset shape, `aisix_llm_cache_read_input_tokens_total` / `..._cache_creation_input_tokens_total` for the additive pair. Merging the two reads into one counter looks tidier and makes every cross-protocol ratio wrong, because the correct denominator (`input + cache_read + cache_creation`) and numerator (`cached + cache_read`) both need to know which shape a sample came from.

## A Config Knob Isn't Shipped Until the Control Plane Exposes It

A user-configurable data-plane feature is not delivered when the Rust side works; it is delivered when a user can reach it through the control plane. DP-only is a half-feature nobody can turn on.

This repo reads its config from etcd, but users never write etcd directly — the control plane (`api7/AISIX-Cloud`, a separate repo) is the only writer. That CP is not a passthrough: it validates every resource against a closed OpenAPI schema (`AISIX-Cloud: openapi/cp-admin.yaml`) and its validator rejects any field or enum value the spec doesn't list, before it is ever written to etcd. So the moment you add a new config surface here — a new `RoutingStrategy` variant, a new per-target field, a new resource knob, a header-driven behavior a user is expected to configure on a resource — a DP that happily reads it from etcd is still unreachable, because the CP will never let that value through and no UI offers it.

- Treat any DP PR that adds or extends a user-facing config surface as automatically implying a paired CP PR. The DP change is not "done" on its own; it's one half of a cross-plane feature. Before calling a routing/resource/config feature complete, confirm the CP can accept and persist the new shape.
- "Done" for such a feature spans four CP layers, none optional: (1) the `cp-admin.yaml` schema (new enum value / field) and its regenerated Go bindings; (2) the Go typed model + request validation + etcd projection under `internal/cpapi/resources/`; (3) the dashboard form field(s) under `dashboard/` plus `messages/en.json` + `zh.json` i18n; (4) paired tests — CP↔DP Go integration in `e2e/cases/` and Playwright for the UI.
- If you can only do the DP half in this PR, say so and file/track the CP issue in the same breath; never let the umbrella task close on DP-only work. A merged DP PR with no CP counterpart is a latent gap, not a shipped feature.
- Pure internal DP mechanics (a new algorithm with no user-set config, an observability metric, an internal refactor) don't need CP work — this rule is specifically about user-configurable surfaces a customer must be able to set.

## A Configured URL Is Opaque

Userinfo (`user:pass@`) may be configured freely in any configured URL, and the gateway neither validates nor redacts it. This holds for every configured URL, HTTP or not (`redis://` included), resource or startup config. Where a configured URL belongs in an output under the audience rules above, its userinfo stays exactly as configured. The URL reaches its outbound client unchanged. Whatever the client does with the userinfo is the behaviour. A URL pattern that restricts the host allows optional userinfo in front of it without inspecting it (`([^/?#\\]*@)?` — `\` is excluded because the URL parser ends an `http` authority there), and it keeps the host after the last `@` on its allow-list. The rule covers userinfo only. A credential query parameter is a separate matter: some log sites mask or drop the query string, and the OIDC `issuer`/`jwks_uri` and MCP `resource_url` checks reject one. Secrets configured outside a URL (API keys, header values) keep their own redaction.

## A Control-Plane Response Decodes Loosely

A data plane may run against a control plane many releases newer than itself, and the etcd read tolerance covers only the resources it loads; the gateway's direct HTTP channels to the control plane need the same tolerance stated for them. Any struct that decodes a control-plane response must never carry `#[serde(deny_unknown_fields)]`, and every field except the one the decision hinges on must be `#[serde(default)]`, so a field the newer control plane added, or an optional one it stopped sending, cannot turn into a hard error on the request path. A response the gateway does not parse today — one it reads only the status of — stays unparsed unless it is decoded under the same rule.

## The Resource Model Is Canonical in cp-admin.yaml

When this repo and the control plane disagree about a resource field's name, enum values, or nesting, the control plane's spec (`AISIX-Cloud: openapi/cp-admin.yaml`) wins and this repo converges to it, because the spec sits behind the CP's closed validator and renders the customer-facing API reference, while this repo's schemas are generated from the implementation.

- Adding or renaming a user-facing resource field starts by defining its name and shape in `cp-admin.yaml` (in the paired CP PR — see the config-knob rule above); the Rust model then implements exactly that name. The naming decision happens once, in the spec — never independently here.
- Renames on the write surface — the DP Admin API and the declarative resources file — converge with `#[serde(alias = "…")]` so existing callers and hand-written files keep working through the deprecation window; never hard-rename a shipped field in one step (an unreleased field with no consumers may rename outright). Regenerate `schemas/` afterwards (`cargo run -p aisix-core --bin dump-schema`, which writes both the strict and the lenient set). A field a stored document carries is answered by the projection rule below and by what etcd can hold (startup `config.yaml` keys have their own rule, further down): a document stays in etcd until something rewrites it, so the gateway must load whatever a control plane at or above the floor may have left there, because a re-projection can skip rows and an older replica can write behind it. A retirement names a floor condition, never a target version. A rename there takes one of two paths, chosen by what the key's absence does:
  - The new key's absence is fail-closed or no-op: a new key the control plane writes, no alias here, and the still-written old key is an ordinary unknown field.
  - Every other case — a row cannot load without the key (a required field), or an optional key whose absence is fail-open or changes what the row means: this side reads both spellings through an alias, the one exception to "no time-boxed compatibility code" below. The control plane keeps writing the old spelling until the floor reaches the release that reads the new one, then writes only the new one and re-projects, so a document never carries both keys of the pair. This side stops reading the old spelling in the release that moves the floor past the last control plane that wrote it. A `release-debt` issue naming that floor condition tracks it, since this side has no marker gate.

  What an alias must never do is carry a field into a new shape; and no document may carry both keys of an aliased pair, because serde fails the row on the duplicate field and it is skipped whole (`aisix-etcd/src/loader.rs`).
- Exactly four divergence axes are registered as intentional and allowed: reference style (names here vs UUIDs in the CP), tenancy scoping (flat here vs org/environment there), credential custody (`key_hash` in documents here vs server-generated plaintext-once there), and CP-derived fields (`cost`, `telemetry_tags`). Anything else that diverges from cp-admin.yaml is drift. The control plane's contract check (`contract-check.yml`, advisory: nightly and on spec changes there) reports any divergence not registered in its `openapi/cross-plane-allowlist.yaml`.

## A Money Amount Never Names a Currency

An organization is priced in its own currency (USD or CNY), so no name for an amount carries one — not a response or error field, a usage-event field, a metric family or label, a config key, a projected-document field, or a Rust identifier. Write `limit`, `spent`, `cost`, never `limit_usd`. The `_usd` spellings still in the tree (the reason keys a control plane keeps writing for gateways at the support floor, and the retired metric names `RETIRED_METRIC_FAMILIES` warns about) are legacy kept only because removing them costs more than it buys — never a pattern to copy. The usage-event, budget-429 and metric-catalog tests assert no `usd` in their keys.

## A Reference, Not a Copy

A document references another resource by id and never carries a copy of another resource's mutable data. The gateway resolves the reference on the read path, through an index keyed on the referenced table's `generation` — never on the snapshot version. Data with its own lifecycle is its own resource kind, under the environment prefix or the global one, never a field inlined into its consumers, even while it has a single reader.

## A Credential Field Takes a Secret Reference

A credential field of a resource may hold `$secret://<store>/<name>`. `aisix-secrets` puts the value in its place between the configuration source and the snapshot every consumer reads, so:

- A new credential field, or a new kind with one, is added to its type's `CredentialFields` (`models/secret_ref.rs`), or a reference there is sent upstream as text. A verification key (`hmac_secret`, `id_signing_key`) is never one of them.
- A row whose reference has no value yet is in the snapshot with that field empty and `unresolved_secret` set. Whoever uses the credential checks it and fails: a provider key through `dispatch::resolve_provider_key`, or `dispatch::require_resolved` where the row is read directly.
- Whatever shows a document (export, Admin API, the on-disk snapshot) reads the source's snapshot, never the resolved one.

## Model Kinds Stay in Lockstep — Two Identities, and the Sub-Dispatch Bypasses

A Model is one table but five kinds (`direct` / `routing` / `ensemble` / `semantic` / `embedding`, plus wildcard display-name aliases), and every request carries two model identities: the caller-addressed entry (may be a virtual parent) and the dispatched target. For direct models they coincide, so a mechanism built and tested against direct models silently never decides the composite case — the most-repeated silent-bug class here.

The five kinds are the cross-plane taxonomy (cp-admin.yaml `kind`); this repo's `model_one_of` implements four dispatch shapes, with `embedding` carried as the `embedding` block on the direct shape (`models/model.rs`). For a wildcard-served request three names are in play — the caller-minted alias, the wildcard row's `display_name`, and the concrete upstream model — and "caller-addressed entry" means the resolved row for the gate/metric family: inline rate-limit buckets, Prometheus metric labels, and health keys use the row's `display_name`, not the caller-minted string. The `upstream_model` half is caller-minted too — `resolve_model` hands dispatch a synthetic Model whose `model_name` is the caller's substituted suffix — so a metric label taken off a resolved Model must go through `usage_attr::metric_model_label_pair`, which collapses both halves to the row's configured identity. Usage-event attribution (`requested_model`) and `model_name` policy conditions intentionally keep the caller-supplied name.

- When you touch a model-keyed mechanism (a limit, a guard, an ACL, a config knob, usage/metric attribution, cache keying), answer in the doc comment: does it key on the requested entry, the dispatched target, or both, and what is the behavior for each of the six shapes.
- The per-target invariant (`crates/aisix-proxy/AGENTS.md`: "a per-model gate binds each target") is written around `resolve_attempt_models` — the routing-group trunk. Ensemble panel/judge (`ProxyModelCaller::call`, the streaming judge) and a semantic router's direct-model targets (`semantic::select_eligible`; a model-group target goes through the trunk) bypass that trunk, so a gate wired only into the trunk is silently absent there. A new per-target gate must be wired into the sub-dispatch paths too, or explicitly deferred with a filed issue. Prefer routing every dispatch through one shared chokepoint so the family can't drift.
- **Strict writes, lenient loads.** `model_one_of` has two variants: the strict schema (the published `schemas/resources/model.schema.json`, every strict validator consumer) forbids a knob a kind never resolves — accepted-but-unread config looks configured and does nothing; the lenient loader keeps the base XOR so stored rows written by an older build still load, with `Model::strip_kind_inapplicable` dropping the dead knob and reporting it as `inapplicable:<field>` through the partial-compat channel. The two lists must mirror each other exactly (strict-forbidden ⇔ lenient-stripped) — a field forbidden-but-not-stripped half-honors; stripped-but-not-forbidden vanishes on load while the write path accepts it. A knob is enforced exactly as written or rejected, never half-honored.
- Never make a field of a projected resource required at the type level. Requiredness belongs in the strict schema (`require_property` in `models/schema.rs`), never in the struct: the loader validates leniently and then deserializes, and a row it cannot deserialize is skipped entirely (`aisix-etcd/src/loader.rs`). Skipping is survivable for a resource the request path treats as optional, but an `api_key` row that fails to load stops authenticating every kind of traffic, not just the feature whose field changed — a far worse outcome than the field defaulting. So a new non-`Option` field, or one that loses `#[serde(default)]`, silently turns every already-projected row into a dead one. Give it a serde default whose meaning is fail-closed, and add it to `required` in the strict schema so the write path still refuses to guess. The control plane must also re-emit the affected collection once (`ReprojectMcpAclOnce` is the pattern) — the stored shape changed, but nothing else re-projects a row whose *content* did not.
  - "In the strict schema" is not automatic: check that the resource has a strict/lenient split, and prove the split with a lenient assertion. A `*_root_schema` that ignores its `strict` flag, or takes none, hands the same `required` list to `LENIENT_SCHEMAS`, and then the requirement you meant for the write path is deleting stored rows instead. A test that reads only the strict schema cannot catch this: it shows a field is required somewhere and can never show it is required only there. The assertion that pins a split is a document validated against both sets: rejected by `validate_<resource>`, accepted by `validate_<resource>_lenient`.
- Never change a projected field's shape or value domain in place; every release from the support floor up must keep loading the row. The upgrade order is control plane first, then data planes, and the mixed-version window is bounded by the floor, not by time: every etcd document the control plane projects must load as a whole row on every DP release from the floor to the current one that knows its kind at all — a kind is the one thing a release can predate, and such a release skips the row as an unknown kind until the gateway is upgraded. The floor is `dpfloor.Version` in the control-plane repo, the single source for its value; it moves only by explicit decision, never per release. What each of those releases accepts is its lenient read schema, vendored by the control plane per release (a verbatim copy of that release's `schemas/resources-lenient/`), which validates every projection against every supported release in CI and, at save time, against the versions the registered gateways report — a projection an older gateway cannot load is refused there (`422 DP_INCOMPATIBLE`) instead of reaching etcd. The save-time half judges by the gateways registered at that moment, so an environment whose gateway has not registered yet is written unchecked; the CI half is what holds unconditionally. So, from this side: an optional field at any depth and a write-path-only tightening are free (every release at or above the floor opens the read schema all the way down); a new resource kind costs no DP work either, though it is the exception above — every release below the one that added it skips each of its rows, reports it under `unknown_kinds[]` rather than `rejected[]`, counts it in `aisix_config_unknown_kind_resources`, and leaves the reload status undisturbed, and nothing refuses or warns about it at save time; a new enum value, or a new variant under an existing `oneOf`, is gated by the control plane at save time and needs nothing here; removing, renaming, or retyping a field an older release requires is banned in place, because a malformed *known* field fails the row and the loader skips it whole. A reshape ships under a new field name, and the old one is never reused.
- This side carries no compat code for a reshape. While the control plane keeps writing the old key for older gateways, a newer DP treats that key as an ordinary unknown field: the lenient loader accepts the row and reports the path through the partial-compat channel exactly as it does for any unknown field, and filtering that key back out of the report is owed by the control plane, the only side that knows it wrote it — until it does, an up-to-date gateway reads as partially compatible for as long as the old key is emitted. No consumed-and-ignored tombstone, no `#[serde(rename = "<old key>")]`: this side carries no time-boxed compatibility code for a reshape, with one exception, and has no marker convention for it. The exception: a key whose absence is not fail-closed or no-op, read through an alias until a floor condition, tracked by a `release-debt` issue (see "Renames on the write surface"). A retired client-facing path is an ordinary deprecation, handled like any other API change. (The DP-emitted `aisix_config_partially_compatible_resources` metric is never filtered at all, whatever the control plane does with its own view.) Two constraints keep the tolerance real here: unknown-field strictness lives in the strict schema (`models/schema.rs`), never in a nested `#[serde(deny_unknown_fields)]` — the loader deserializes the same types and cannot opt out of a type-level guard; and `serde_ignored` never fires inside serde-buffered content (a `#[serde(flatten)]`ed tagged enum, an untagged variant), so those resources take their report from `unknown_field_paths` instead of loading silently. Whenever new semantics are invisible to an older release, its default there must be fail-closed or no-op; if it would be fail-open, the control plane projects a restrictive old-shape value instead.
- `ensemble` is an experimental surface. Its known parity gaps — member `allowed_cidrs`/cooldown/health consumption, Prometheus token+spend attribution, response caching, parent-level generic knobs — are deliberate TODOs under a single future design pass. Guardrail scope is not among them (next bullet). Do not piecemeal-fix one gap ahead of that pass, and do not re-audit them as fresh findings. (The one exception is a marshal-family or shared-chokepoint change where covering ensemble is a one-line parallel edit, e.g. projecting an entry-level field the DP already enforces.)
- **Guardrail attachment is the one entry-scoped per-model gate, by design.** A guardrail attached to a model runs only for requests addressed to that model; when the model is reached as a member of a routing, semantic, or ensemble group, its guardrails do not run, and the operator attaches the guardrail to the group instead. The chain is resolved once from the addressed entry before a target is picked, so an input guardrail's verdict does not depend on which member a failover lands on. Do not "fix" a member-scoped guardrail into running for group traffic, do not re-audit it as a finding, and do not cite it as precedent for scoping any other per-model gate to the entry: it is the exception because the decision is about which entry the caller addressed, not about a member's own configuration.
- Adding a new kind = sweeping every existing model-keyed mechanism against it (grep the kind predicates in `models/model.rs`; every hit re-answers the questions above).

## A Guardrail's Scope Is Its Attachments and Nothing Else

There is no implicit scope. `build_index_from_snapshot` puts a guardrail in the index once per enabled attachment, and a guardrail with none governs nothing — on either source. Declaring one without an attachment is not an error, because its scope target may simply have been deleted.

An implicit default would key on the absence of rows, which is what makes it dangerous: deleting the one model a guardrail was scoped to removes its last attachment, and a zero-attachment default would thereby widen the guardrail to all traffic, silently, on a security control. Do not reintroduce a default of any shape, and in particular do not give the resources file one "for convenience": a resources file carries `guardrail_attachments` documents exactly as the control plane projects them and the same loader reads both sources, so they answer the scoping question the same way. A convenience default in one of them is a divergence a standalone user cannot see.

The export follows from that: `aisix export` emits every guardrail and every attachment as stored, and warns about an attachment whose `scope_id` names nothing it exported — never drops or rewrites one, because the file must scope exactly what etcd scoped.

## An Absent Config Block Means Off

An optional block on a projected resource must resolve, when absent, to the feature being off — and so must the block's own `enabled` flag when the operator wrote the block and omitted the flag. A default that switches behavior on instead is not visible from either end: the console renders the block from the stored document and shows a block nobody wrote as disabled, so the first sign is the behavior.

Three things this does not govern. The other knobs inside a block whose `enabled` was set. A resource row's own `enabled`, which every collection defaults to `true` — creating the row is the opt-in. And a fail-closed default, which restricts rather than enables. The startup `Config` is a separate contract: an absent `observability:` block still binds the metrics listener, deliberately.

Say what omitting the block means in `cp-admin.yaml` — the spec the published API reference renders, and the one artifact both planes read. (`cooldown` is the precedent.)

## A Retired Startup-Config Key Is Deleted Outright

The startup `Config` and its blocks carry no `deny_unknown_fields`: a key the gateway does not know — in `config.yaml` or an `AISIX_*` variable under a real section — is ignored, and boot logs one WARN per ignored key naming its full path (`Config::ignored_keys`). That WARN is what covers a config still carrying a retired key, so a retired startup-config key is deleted outright: drop the field, its struct, its `config.example.yaml` / `config.managed.yaml` entry and any `ENV_LIST_PARSE_KEYS` entry. No consumed-and-ignored tombstone, no `Option<…>` kept only to detect presence. State the removal plainly in the PR description and the commit message — the release notes are built from them, and the upgrade note telling users to delete the key comes from there. `ObservabilityConfig::retired_settings` is for a retired *value* of a live key (a spend-metric name in `metrics.labels`), not for a key.

## A Startup-Config Key Ships With the Helm Chart

A new or changed startup-config key — a field of `Config` in `crates/aisix-core/src/config.rs`, or a changed default of one — is not delivered until the public gateway chart carries it. The chart is `charts/aisix` in `api7/api7-helm-chart`. Its `values.yaml` `config:` block mirrors the startup file one-to-one — same sections, same key names, every key listed with the gateway's own default — and is rendered into the config file the gateway boots from, so a key the chart does not list is a key Kubernetes users can only reach through ad-hoc environment variables. Open the chart PR in the same effort, with the key under the same path and the same default. Open it as a draft, add the `aisix-hold-for-release` label, and name this repository's pull request in its body as `api7/aisix#<N>`: the release process finds held chart PRs by that label and decides from that reference whether a release ships the key. The chart PR merges with the chart bump of the release that ships the key, not before: the chart is only run with its own `appVersion` image, an older gateway ignores a key it does not know, which leaves the setting unapplied, and the chart's CI checks `config:` against the reference below at the `appVersion` tag. Two kinds of key are not listed in `config:`: keys the chart sets from its own values (listen addresses, the control-plane connection, `resources_file`, `admin`, most of `etcd`) and keys that hold a secret (a password, a credential-bearing URL). Both are named in the chart's `charts/aisix/config-policy.yaml`; a new key of either kind goes there instead.

`config.reference.json` at the repository root is the machine-readable half of that contract: every startup key, including the sub-keys of optional blocks and list elements, with the value the gateway uses when the file writes its block but not the key; an optional block that is off unless written is `null` in `defaults`, which is how the chart lists it too. The chart's drift check compares sub-keys too: a new sub-key there fails the chart's CI until the chart's `config-policy.yaml` accounts for it, and one that holds a secret must be added to that file's `secrets` list. `config_reference_matches_the_defaults` fails when it is stale; regenerate it with `UPDATE_CONFIG_REFERENCE=1 cargo test -p aisix-core config_reference` and commit it.

## The Gateway's Own Cryptography Runs on aws-lc-rs

The `fips` cargo feature (the `-fips` images) runs TLS and every security-relevant operation of the gateway's own on the AWS-LC FIPS module. That only holds while those operations go through `aws_lc_rs`: sealing, MACs, key derivation, digests that authenticate a caller or a flow (API key hashing, PKCE), and random bytes that become a secret, a token or a nonce. Reaching for `ring`, a RustCrypto crate or `rand` there compiles fine in both builds and silently takes the operation out of the module. A new `rustls` client or server config must pass `tls_policy::require_fips` (as `upstream_tls` and the server's listeners do), so a FIPS build fails at startup rather than serve a non-approved handshake. A sealed value whose format changes (ids, cursors, owner tokens, the reasoning envelope, MCP session tokens) gets a distinguishable new marker, and the default build keeps opening the earlier format behind `#[cfg(not(feature = "fips"))]` — such values are long-lived in clients and providers' metadata.

## AISIX Product Terminology

Use the following terms in public prose, generated API descriptions, release
notes, and configuration comments:

- **AISIX** is the descriptive name for the product suite containing
  AISIX OSS, AISIX Enterprise, and AISIX Cloud. Use it for suite-wide and
  discovery surfaces, not as the name of this repository's product or the
  shared gateway runtime.
- **AISIX OSS** is the open-source product implemented by this repository.
  After establishing the product, use **AISIX gateway** or **gateway** for its
  runtime. Do not use **AISIX OSS** as the name of the shared gateway runtime.
- **AISIX Enterprise** is the customer-hosted commercial product. The customer
  operates its control plane, dashboard, data stores, and AISIX gateways.
- **AISIX Cloud** is the API7-hosted commercial product. API7 operates its
  control plane and dashboard; the customer operates the AISIX gateways.
- Treat AISIX OSS, AISIX Enterprise, and AISIX Cloud as parallel products. Do
  not describe AISIX Cloud as an umbrella with Hybrid Cloud and On-Premises
  deployment options. Retire **Hybrid Cloud** and product-name uses of
  **On-Premises** from current public prose.
- The same gateway binary runs in all three products. A shared binary does not
  imply identical product behavior or configuration surfaces.
- **Open-source AISIX gateway** is a valid descriptive component phrase, not a
  product name. Use it when emphasizing the gateway's license or distinguishing
  direct OSS operation, and do not replace it mechanically with **AISIX OSS
  gateway**. Otherwise, use **AISIX gateway** or **gateway**.
- An AISIX gateway is a **data plane** only within AISIX Enterprise or AISIX
  Cloud architecture. Do not call a gateway running as AISIX OSS a data plane.
- Do not use **standalone gateway** as a product label. `standalone mode` and
  `managed mode` remain valid when describing runtime behavior.
- Avoid unqualified **self-hosted**. Name the component being operated, such as
  AISIX OSS, the AISIX Enterprise control plane, or a self-hosted upstream
  service.
- The Dashboard is the control plane's user interface, not the whole control
  plane. Live AI requests pass through the gateway directly and do not pass
  through the AISIX Enterprise or AISIX Cloud control plane.
- Preserve compatibility-sensitive identifiers such as `managed.enabled`,
  `standalone mode`, `managed mode`, environment-variable names, image names,
  routes, repository names, and historical release records unless an explicit
  migration includes them.

## Documentation Lives in api7/docs

User-facing documentation is maintained in the `api7/docs` repository (published to <https://docs.api7.ai/ai-gateway/>), not in this repo, so one site stays authoritative.

- Do not add or keep prose docs under `docs/` here, not even temporarily. When a feature needs documentation, add or update the page in `api7/docs` and link to its `docs.api7.ai` URL (e.g. from the README).
- Only user-facing *prose* moves out. Code-level doc comments stay with the code — including the generated API reference below.

## Generated API Documentation

Some source comments are rendered into user-facing API references.

When editing Admin API resource models under `crates/aisix-core/src/models` or OpenAPI assembly in `crates/aisix-admin/src/openapi.rs`:

- Write descriptions as public API reference text, not internal implementation notes.
- Avoid internal shorthand such as DP, CP, kine row, wire shape, mock server, bridge dispatch, or issue-only context.
- Avoid excessive inline code. Use it only for exact field names, enum values, routes, headers, environment variables, and literal response values.
- Do not describe stable defaults only in prose. Expose them as OpenAPI `default` values when the runtime behavior has a fixed default.
- For computed fallback behavior, describe what happens when the field is omitted instead of calling it a schema default.
- Regenerate resource schemas with `cargo run -p aisix-core --bin dump-schema` after changing model comments.
- Any change under `schemas/resources*` must be checked locally with `cargo test -p aisix-core --test resource_schema_characterization`, which a name-filtered `cargo test … <topic>` run never executes.
- Verify the generated Admin API OpenAPI with `cargo run -p aisix-admin --bin dump-openapi > /tmp/admin-api.openapi.json` after changing Admin API routes, OpenAPI metadata, or generated descriptions.
- Preview or inspect the served OpenAPI when changing generated descriptions.
