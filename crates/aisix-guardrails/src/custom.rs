//! kind=custom guardrail — screening by an operator-supplied script.
//!
//! The operator writes an ES module; the gateway runs it in a sandboxed
//! engine (quickjs-ng, embedded via rquickjs) once per hook invocation. It
//! exists so a screening service that speaks its own protocol can be reached
//! without deploying a separate adapter in front of it.
//!
//! Script contract:
//!
//! ```js
//! export async function checkInput(ctx)  { /* -> verdict */ }
//! export async function checkOutput(ctx) { /* -> verdict */ }
//! ```
//!
//! `ctx` carries `{ hook, text, segments, messages, model, secrets }`. A
//! verdict is `{ action: "none" }` (or the synonym `{ action: "allow" }`),
//! `{ action: "block", reason, reason_code }`, or `{ action: "mask",
//! segments }` where `segments` is positionally aligned with `ctx.segments`.
//!
//! `ctx.segments` holds the texts a mask can rewrite first, then the ones
//! it cannot: signed thinking text, and a tool call's name and its
//! arguments' parameter names and numbers, each distinct one once. A script
//! returns those as they came: a change to one is not applied, and the text
//! goes out as it was, on the record. On a call site that offers one text,
//! `ctx.text` is that text and the names and numbers are part of it.
//! `ctx.messages` leaves the name, the parameter names and the numbers out
//! and has the signed thinking text first, so its last entry is the latest
//! message. When it would have no entry, it has `ctx.text` as the only one.
//!
//! A hook whose function the module does not export is an Allow, so one
//! script may cover one direction.
//!
//! The vocabulary is CLOSED — [`ACTION_VOCABULARY`] is all of it. A hook
//! that returns anything else, or returns nothing, has not screened the
//! content, so it is a script FAULT and not a decision: `fail_open`
//! settles what happens to the request, and the failure is reported as a
//! fault everywhere an operator looks. It never wears a content block's
//! clothes — not in the caller's error envelope (which says the guardrail
//! could not evaluate the request and carries `error.code =
//! "guardrail_unavailable"`), not in the audit hit (`blocked_unavailable`),
//! and not in the `error_type` on the latency histogram. An operator
//! reading any one of those three can tell "my script is broken" from "my
//! policy is firing", which is the whole point: the two are otherwise the
//! same 422 and the same universal-block symptom.
//!
//! A script can allow, block, OR rewrite. Rewriting rides the same async
//! segment pass the built-in remote redacting kinds use
//! ([`Guardrail::moderate_input_segments`]): the script receives the text
//! slots as `ctx.segments` and returns a replacement per slot — on a
//! non-streaming body, at the end of a streamed one, and on each window of
//! a stream a relay releases with write-back
//! ([`Guardrail::moderate_output_window`]), which holds the window's
//! trailing `window_overlap_size` chars until the next window has scanned
//! them. On a call site that cannot substitute text back, the text a `mask`
//! decision changes is released as it was and reported
//! ([`SegmentsOutcome::unplaced`]).
//!
//! Scripts also get the primitives the built-in kinds need in order to
//! reach their own providers, so the kind can express what they express:
//! `crypto` (HMAC-SHA1/SHA256 with chainable key encodings, SHA-1/SHA-256,
//! base64, UUID) for signed provider protocols, and `aisix.embed` for
//! semantic screening against the environment's own embedding model
//! through the gateway's provider bridge.
//!
//! **Two independent budgets, because neither covers the other.** The
//! engine's interrupt handler is called while bytecode executes, so it stops
//! a runaway loop but never fires on a script parked on a pending `fetch`.
//! An outer wall-clock timeout catches that case but cannot interrupt a
//! tight loop that never yields. `timeout_ms` arms both.
//!
//! The script is parsed once at chain-build time, WITHOUT being evaluated
//! ([`validate`]) — one parse per chain build rather than one per request,
//! and no operator code runs on the config-apply path.
//!
//! Where the failure first surfaces depends on the entry point, not the
//! source. `aisix validate` reports the row through
//! `unbuildable_guardrail_rows` and exits non-zero. A serving gateway logs
//! it and publishes a runtime rejection to `/status/config`, metrics, and
//! managed-mode heartbeats, as part of applying the configuration that
//! carries the row. cp-api's own esbuild pass catches the common case at
//! save time.
//!
//! Each invocation gets a brand-new runtime and context (~215µs), so no
//! state survives between requests and the memory ceiling applies per call.
//! The module is re-parsed inside that fresh context rather than reloaded
//! from cached bytecode: this crate is `forbid(unsafe_code)` and
//! `Module::load` is an `unsafe` call, which is not a trade worth making
//! for a parse that costs a fraction of the sandbox it runs in.
//!
//! Behavior matrix. The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `CustomConfig::output_fail_open` (default fail-closed) on the OUTPUT hook:
//!
//! | Outcome                                | `fail_open` | Verdict                            |
//! |----------------------------------------|-------------|------------------------------------|
//! | returns `{action:"none"}` / `"allow"`  | n/a         | Allow                              |
//! | hook function not exported             | n/a         | Allow                              |
//! | returns `{action:"block"}`             | n/a         | Block { reason }                   |
//! | returns `{action:"mask"}`              | n/a         | Allow with rewritten segments      |
//! | `mask` that changes no segment         | n/a         | Allow                              |
//! | `mask` where write-back is impossible  | n/a         | Allow, reported                    |
//! | `mask` of a text that cannot change    | n/a         | Allow, with that text as it was    |
//! | `mask` with a mismatched slot count    | true        | Bypass { "custom_bad_verdict" }    |
//! | wall-clock budget elapsed              | true        | Bypass { "custom_timeout" }        |
//! | script threw                           | true        | Bypass { "custom_script_error" }   |
//! | `max_memory_bytes` was not enough      | true        | Bypass { "custom_out_of_memory" }  |
//! | returned an action outside the vocabulary | true     | Bypass { "custom_unknown_action" } |
//! | returned nothing / no `action` field   | true        | Bypass { "custom_no_verdict" }     |
//! | returned a shape that is not a verdict | true        | Bypass { "custom_bad_verdict" }    |
//! | engine could not start                 | true        | Bypass { "custom_engine_error" }   |
//! | any failure                            | false       | Block { unavailable: <that tag> }  |

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_core::models::{CustomConfig, GuardrailHookPoint};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use rquickjs::{CatchResultExt, Module};

use crate::{
    EmbedError, Guardrail, GuardrailVerdict, SegmentMark, SegmentsOutcome, StreamOutputPolicy,
};

/// Module name the script is compiled under. Shows up in the JS stack trace
/// a thrown error carries, so keep it recognisable to the operator.
const MODULE_NAME: &str = "guardrail.js";

/// The complete set of `action` values a verdict may carry, as one string.
///
/// It rides every diagnostic a verdict mistake produces, because the whole
/// failure mode is an operator who does not know what the vocabulary is:
/// a log line that says "unknown action" and stops has told them their
/// script is wrong without telling them what right looks like.
const ACTION_VOCABULARY: &str = "none | allow | block | mask";

/// Share of the sandbox heap one fetch body may occupy. A body has to fit
/// alongside the host JSON that carries it, the `JSON.parse` result, and
/// the response object built from it — so spending the whole heap on the
/// body guarantees the parse that follows cannot run.
const MAX_BODY_HEAP_FRACTION: usize = 4;

/// Engine stack ceiling. Independent of `max_memory_bytes`: deep recursion
/// exhausts the native stack long before the JS heap, and the default would
/// let it reach the host's guard page.
const MAX_STACK_BYTES: usize = 512 * 1024;

/// Host surface installed into every fresh context before the operator's
/// module is loaded. `__hostFetch` and `__hostLog` are the only two Rust
/// entry points; everything an operator writes against is defined here, in
/// the familiar shape, so ordinary `fetch`/`console` code works verbatim.
///
/// `text()` and `json()` return plain values rather than promises — the body
/// has already been read by the time the response object exists, and
/// `await` on a non-thenable is a no-op, so `await resp.json()` still reads
/// naturally.
const PRELUDE: &str = r#"
globalThis.fetch = async function (url, init) {
  const raw = await __hostFetch(String(url), init === undefined || init === null ? null : JSON.stringify(init));
  const r = JSON.parse(raw);
  if (r.error) { throw new Error(r.error); }
  return {
    status: r.status,
    ok: r.ok,
    headers: r.headers,
    text: function () { return r.body; },
    json: function () { return JSON.parse(r.body); },
  };
};
const __fmt = function (args) {
  return Array.prototype.map.call(args, function (a) {
    if (typeof a === "string") { return a; }
    try { return JSON.stringify(a); } catch (e) { return String(a); }
  }).join(" ");
};
globalThis.console = {
  log:   function () { __hostLog("info",  __fmt(arguments)); },
  info:  function () { __hostLog("info",  __fmt(arguments)); },
  warn:  function () { __hostLog("warn",  __fmt(arguments)); },
  error: function () { __hostLog("error", __fmt(arguments)); },
  debug: function () { __hostLog("debug", __fmt(arguments)); },
};
const __unwrap = function (raw) {
  const r = JSON.parse(raw);
  if (r.error) { throw new Error(r.error); }
  return r.value;
};
globalThis.crypto = {
  // key/out encodings are what make a signing CHAIN expressible: AWS SigV4
  // feeds each HMAC's raw output in as the next one's key, so the key has
  // to be acceptable as hex, not only as text.
  hmac: function (alg, key, data, outEncoding, keyEncoding) {
    return __unwrap(__hostHmac(alg, String(key), keyEncoding || "utf8", String(data), outEncoding || "hex"));
  },
  hash: function (alg, data, outEncoding) {
    return __unwrap(__hostHash(alg, String(data), outEncoding || "hex"));
  },
  base64Encode: function (data) { return __unwrap(__hostBase64("encode", String(data))); },
  base64Decode: function (data) { return __unwrap(__hostBase64("decode", String(data))); },
  randomUUID: function () { return __hostUuid(); },
};
globalThis.aisix = {
  // Screening against the environment's own embedding model, through the
  // same provider bridge the built-in semantic kind uses — a script cannot
  // reach it any other way without being handed separate credentials.
  embed: async function (model, texts) {
    const raw = await __hostEmbed(String(model), JSON.stringify(texts));
    const r = JSON.parse(raw);
    if (r.error) { throw new Error(r.error); }
    return r.vectors;
  },
};
"#;

/// One `kind: custom` row, materialised into a request-time runner.
pub struct CustomGuardrail {
    /// Operator-facing row name. Used for log labels and to disambiguate
    /// rows in a block reason; the trait's static `name()` stays "custom"
    /// so metric cardinality does not follow row names.
    row_name: String,
    /// The operator's module source, validated at build time. Each
    /// invocation declares it in its own fresh context — this crate is
    /// `forbid(unsafe_code)` and reloading precompiled bytecode is an
    /// `unsafe` call, so the module is parsed per invocation instead. It
    /// costs a fraction of the sandbox setup it happens inside.
    script: Arc<String>,
    secrets: Arc<BTreeMap<String, String>>,
    hook_point: GuardrailHookPoint,
    fail_open: bool,
    output_fail_open: bool,
    budget: Duration,
    max_memory_bytes: usize,
    stream_processing_mode: String,
    window_size: usize,
    window_overlap_size: usize,
    max_buffer_bytes: usize,
    on_buffer_exceeded_fail_open: bool,
    http: Arc<reqwest::Client>,
    /// The gateway's own embedding dispatcher, so a script can screen
    /// semantically against the environment's configured embedding model.
    /// Empty when the chain was built without one — `aisix.embed` then
    /// throws, which the script can catch.
    embedder: crate::GuardrailEmbedderSlot,
}

impl CustomGuardrail {
    /// Validate the operator's script and materialise the row.
    ///
    /// Parses WITHOUT evaluating: a syntax error is returned here, on the
    /// config-apply path, while nothing the operator wrote has run yet.
    pub fn new(
        row_name: impl Into<String>,
        cfg: &CustomConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        embedder: crate::GuardrailEmbedderSlot,
    ) -> Result<Self, crate::build::BuildError> {
        let row_name = row_name.into();
        let hooks = validate(&cfg.script).map_err(crate::build::BuildError::ScriptCompile)?;
        if !hooks.input && !hooks.output {
            tracing::warn!(
                guardrail_name = %row_name,
                "custom guardrail script exports neither checkInput nor checkOutput; it \
                 checks nothing",
            );
        }
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the script's destination reaps them.
        let http = crate::http_client()?;
        Ok(Self {
            row_name,
            script: Arc::new(cfg.script.clone()),
            secrets: Arc::new(cfg.secrets.clone()),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            budget: Duration::from_millis(u64::from(cfg.timeout_ms)),
            max_memory_bytes: usize::try_from(cfg.max_memory_bytes).unwrap_or(usize::MAX),
            stream_processing_mode: cfg.stream_processing_mode.clone(),
            window_size: cfg.window_size as usize,
            window_overlap_size: cfg.window_overlap_size as usize,
            max_buffer_bytes: usize::try_from(cfg.max_buffer_bytes).unwrap_or(usize::MAX),
            on_buffer_exceeded_fail_open: cfg.on_buffer_exceeded == "fail_open",
            http: Arc::new(http),
            embedder,
        })
    }

    fn hook_enabled(&self, want: GuardrailHookPoint) -> bool {
        matches!(self.hook_point, GuardrailHookPoint::Both) || self.hook_point == want
    }

    /// Run one exported hook function against `ctx_json`.
    async fn run_hook(&self, func: &str, ctx_json: String) -> Result<ScriptOutcome, ScriptFailure> {
        match tokio::time::timeout(self.budget, self.invoke(func, ctx_json)).await {
            // The wall-clock budget covers a script parked on a pending
            // call, which the interrupt handler never sees.
            Err(_elapsed) => Err(ScriptFailure::Timeout),
            Ok(other) => other,
        }
    }

    /// Run a hook over `texts`, the segments of `ctx_json`, and read its
    /// verdict.
    async fn screen(
        &self,
        func: &str,
        ctx_json: serde_json::Result<String>,
        texts: &[String],
        fail_open: bool,
    ) -> SegmentsOutcome {
        let ran = match ctx_json {
            Ok(json) => {
                let input_bytes = json.len();
                let ran = self.run_hook(func, json).await;
                if matches!(ran, Err(ScriptFailure::OutOfMemory)) {
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        input_bytes,
                        max_memory_bytes = self.max_memory_bytes,
                        "custom guardrail ran out of memory; raise max_memory_bytes for \
                         content of this size",
                    );
                }
                ran
            }
            Err(_) => Err(ScriptFailure::Engine),
        };
        let segments = match ran {
            Ok(ScriptOutcome::NotExported | ScriptOutcome::Allow) => {
                return SegmentsOutcome::allow()
            }
            Ok(ScriptOutcome::Block(verdict)) => return SegmentsOutcome::from_verdict(verdict),
            Ok(ScriptOutcome::Mask { segments }) => segments,
            Err(failure) => {
                return SegmentsOutcome::from_verdict(self.handle_failure(failure, fail_open))
            }
        };
        // Positional substitution is the whole contract; a script
        // that returns a different number of slots would silently
        // shift content from one message onto another.
        if segments.len() != texts.len() {
            tracing::warn!(
                guardrail_name = %self.row_name,
                returned = segments.len(),
                expected = texts.len(),
                "custom guardrail returned a mismatched number of masked segments",
            );
            return SegmentsOutcome::from_verdict(
                self.handle_failure(ScriptFailure::BadVerdict, fail_open),
            );
        }
        // Custom code must not choose persistent telemetry keys or values
        // from `ctx.text`/`ctx.secrets`, so what a mask reports is the
        // code-owned kind and the number of slots it changed.
        let counts = vec![BTreeMap::from([("custom".to_owned(), 1)]); texts.len()];
        SegmentsOutcome::masked(texts, segments, counts)
    }

    /// Run a hook at a call site that CAN write rewritten text back.
    ///
    /// `marks[i]` says what `texts[i]` is, where the caller knows. The last
    /// entry of `ctx.messages` has to be the latest message, so a tool call's
    /// names and numbers, no message of their own, are left out, and signed
    /// reasoning, whose place in the conversation is not known here, leads.
    /// Where nothing else is left, the joined text is the one
    /// message, so a script may count on a last entry.
    async fn moderate(
        &self,
        texts: &[String],
        marks: Option<&[SegmentMark]>,
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        use crate::SegmentRole::{ScanOnly, Unwritable};
        // The response side is the assistant's, as `check_output` says.
        let (func, hook, want, role, fail_open) = if input {
            (
                "checkInput",
                "input",
                GuardrailHookPoint::Input,
                aisix_gateway::Role::User,
                self.fail_open,
            )
        } else {
            (
                "checkOutput",
                "output",
                GuardrailHookPoint::Output,
                aisix_gateway::Role::Assistant,
                self.output_fail_open,
            )
        };
        if !self.hook_enabled(want) {
            return SegmentsOutcome::allow();
        }
        let mark = |i: usize| marks.and_then(|marks| marks.get(i));
        let (signed, rest): (Vec<_>, Vec<_>) = texts
            .iter()
            .enumerate()
            .filter(|(i, _)| mark(*i).is_none_or(|m| !matches!(m.role, Unwritable | ScanOnly)))
            .partition(|(i, _)| mark(*i).is_some_and(|m| m.signed));
        let mut messages: Vec<ScriptMessage> = signed
            .into_iter()
            .chain(rest)
            .map(|(_, t)| ScriptMessage {
                role,
                text: t.clone(),
            })
            .collect();
        let joined = texts.join("\n");
        if messages.is_empty() && !texts.is_empty() {
            messages.push(ScriptMessage {
                role,
                text: joined.clone(),
            });
        }
        let ctx = ScriptContext {
            hook,
            text: &joined,
            segments: texts,
            messages: &messages,
            model,
            secrets: &self.secrets,
        };
        let json = serde_json::to_string(&ctx);
        // The script gets the JSON alone, and may wait long on its service.
        drop((messages, joined));
        self.screen(func, json, texts, fail_open).await
    }

    /// One invocation in a brand-new sandbox. `Ok(None)` means the module
    /// does not export `func`, which is an Allow rather than an error.
    async fn invoke(&self, func: &str, ctx_json: String) -> Result<ScriptOutcome, ScriptFailure> {
        let runtime = rquickjs::AsyncRuntime::new().map_err(|e| {
            tracing::error!(guardrail_name = %self.row_name, error = %e, "custom guardrail engine start failed");
            ScriptFailure::Engine
        })?;
        runtime.set_memory_limit(self.max_memory_bytes).await;
        runtime.set_max_stack_size(MAX_STACK_BYTES).await;

        // Stops a tight loop that never yields; the outer timeout cannot,
        // because such a script never returns control to the executor.
        let deadline = Instant::now() + self.budget;
        runtime
            .set_interrupt_handler(Some(Box::new(move || Instant::now() > deadline)))
            .await;

        let context = rquickjs::AsyncContext::full(&runtime).await.map_err(|e| {
            tracing::error!(guardrail_name = %self.row_name, error = %e, "custom guardrail context start failed");
            ScriptFailure::Engine
        })?;

        let script = Arc::clone(&self.script);
        let http = Arc::clone(&self.http);
        let row_name = self.row_name.clone();
        let func = func.to_owned();
        let body_cap = self.max_memory_bytes / MAX_BODY_HEAP_FRACTION;
        let embedder = self.embedder.clone();
        let embed_budget = self.budget;

        let ran = context
            .async_with(async |ctx| {
                install_host(
                    &ctx,
                    http,
                    row_name.clone(),
                    body_cap,
                    embedder,
                    embed_budget,
                )?;

                let module = Module::declare(ctx.clone(), MODULE_NAME, script.as_str())
                    .catch(&ctx)
                    .map_err(|e| threw(&row_name, "parse", e, deadline))?;
                let (module, pending) = module
                    .eval()
                    .catch(&ctx)
                    .map_err(|e| threw(&row_name, "eval", e, deadline))?;
                pending
                    .into_future::<()>()
                    .await
                    .catch(&ctx)
                    .map_err(|e| threw(&row_name, "eval", e, deadline))?;

                // A script may cover one direction only; the hook it does
                // not export is an Allow, not a misconfiguration.
                let Ok(hook) = module.get::<_, rquickjs::Function<'_>>(func.as_str()) else {
                    return Ok(None);
                };

                let arg = ctx
                    .json_parse(ctx_json)
                    .catch(&ctx)
                    .map_err(|e| threw(&row_name, "context", e, deadline))?;
                let returned: rquickjs::Value<'_> = hook
                    .call((arg,))
                    .catch(&ctx)
                    .map_err(|e| threw(&row_name, "call", e, deadline))?;

                // The contract is `async function`, but a plain function
                // returning a verdict object is just as valid — resolve
                // only what is actually a promise.
                let resolved = match returned.as_promise() {
                    Some(promise) => promise
                        .clone()
                        .into_future::<rquickjs::Value<'_>>()
                        .await
                        .catch(&ctx)
                        .map_err(|e| threw(&row_name, "call", e, deadline))?,
                    None => returned,
                };

                let json = ctx
                    .json_stringify(resolved)
                    .catch(&ctx)
                    .map_err(|e| threw(&row_name, "verdict", e, deadline))?;
                // Distinguished here, while the two are still separable: a
                // hook the module never exported is an Allow above, whereas
                // a hook that returned `undefined` decided nothing and must
                // not be read as one.
                match json.and_then(|s| s.to_string().ok()) {
                    Some(json) => Ok(Some(json)),
                    None => {
                        tracing::warn!(
                            guardrail_name = %row_name,
                            expected = ACTION_VOCABULARY,
                            "custom guardrail hook returned nothing instead of a verdict; \
                             the request is NOT screened and will be refused unless \
                             fail_open is set",
                        );
                        Err(ScriptFailure::NoVerdict)
                    }
                }
            })
            .await;
        let raw: Result<Option<String>, ScriptFailure> = match ran {
            Ok(raw) => raw,
            // A job the hook queued threw: log what it threw, which only the
            // runtime still holds.
            Err(e) if Instant::now() < deadline => {
                let thrown = context.with(|ctx| job_exception(&ctx, &e)).await;
                Err(threw(&self.row_name, "job", thrown, deadline))
            }
            Err(e) => Err(threw(&self.row_name, "job", e, deadline)),
        };

        match raw? {
            None => Ok(ScriptOutcome::NotExported),
            Some(json) => self.parse_verdict(&json),
        }
    }

    /// Translate the script's return value into an outcome.
    fn parse_verdict(&self, json: &str) -> Result<ScriptOutcome, ScriptFailure> {
        let parsed: ScriptVerdict<'_> = match serde_json::from_str(json) {
            Ok(parsed) => parsed,
            Err(_) => return Err(self.malformed_verdict(json)),
        };
        match parsed.action.as_str() {
            // `none` is the original spelling and `allow` the word most
            // operators reach for first; both mean the same decision, and
            // refusing one of them buys nothing but a support ticket. The
            // vocabulary stays CLOSED at these four — an open-ended synonym
            // list can never be complete, so anything else is reported as
            // the authoring mistake it is rather than silently guessed at.
            "none" | "allow" => Ok(ScriptOutcome::Allow),
            "block" => {
                // Both fields are operator-authored and land in ops logs
                // only — `Block.reason` never reaches the wire envelope
                // (#153), so neither can leak scanned content to a caller.
                let text = |raw: Option<&_>| raw.map(reason_text);
                let detail = match (text(parsed.reason_code), text(parsed.reason)) {
                    (Some(code), Some(reason)) => format!("{code}: {reason}"),
                    (Some(code), None) => code,
                    (None, Some(reason)) => reason,
                    (None, None) => "no reason given".to_owned(),
                };
                Ok(ScriptOutcome::Block(GuardrailVerdict::block(format!(
                    "custom script blocked ({detail}) (row: {})",
                    self.row_name
                ))))
            }
            "mask" => {
                let Some(segments) = parsed.segments else {
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        "custom guardrail asked to mask without returning segments; the \
                         request is NOT screened and will be refused unless fail_open is set",
                    );
                    return Err(ScriptFailure::BadVerdict);
                };
                let Ok(segments) = serde_json::from_str(segments.get()) else {
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        "custom guardrail returned `segments` that is not an array of \
                         strings; the request is NOT screened and will be refused unless \
                         fail_open is set",
                    );
                    return Err(ScriptFailure::BadVerdict);
                };
                Ok(ScriptOutcome::Mask { segments })
            }
            other => {
                tracing::warn!(
                    guardrail_name = %self.row_name,
                    action = %clip(other),
                    expected = ACTION_VOCABULARY,
                    "custom guardrail returned an unknown action; the request is NOT \
                     screened and will be refused unless fail_open is set",
                );
                Err(ScriptFailure::UnknownAction)
            }
        }
    }

    /// Classify a return value `serde` could not read as a verdict.
    ///
    /// "Decided nothing" and "returned a shape that is not a verdict" are
    /// different authoring mistakes with different fixes, so they get
    /// different tags — `{}` / `null` is a script that fell off a path,
    /// while `"block"` / `42` is a script written against the wrong
    /// contract. Both stay failures: a hook that did not state a decision
    /// has not screened the content, and reading silence as consent is
    /// exactly the open door `fail_open: false` exists to close.
    fn malformed_verdict(&self, json: &str) -> ScriptFailure {
        let value: Option<serde_json::Value> = serde_json::from_str(json).ok();
        let (failure, detail) = match &value {
            None | Some(serde_json::Value::Null) => (ScriptFailure::NoVerdict, "no value"),
            Some(serde_json::Value::Object(map)) if !map.contains_key("action") => {
                (ScriptFailure::NoVerdict, "object without an `action` field")
            }
            Some(serde_json::Value::Object(_)) => {
                (ScriptFailure::BadVerdict, "`action` is not a string")
            }
            Some(_) => (ScriptFailure::BadVerdict, "not an object"),
        };
        tracing::warn!(
            guardrail_name = %self.row_name,
            detail = detail,
            expected = ACTION_VOCABULARY,
            "custom guardrail returned a value that is not a verdict object; the \
             request is NOT screened and will be refused unless fail_open is set",
        );
        failure
    }

    fn handle_failure(&self, failure: ScriptFailure, fail_open: bool) -> GuardrailVerdict {
        let tag = failure.bypass_tag();
        tracing::warn!(
            guardrail_name = %self.row_name,
            failure = ?failure,
            fail_open = fail_open,
            "custom guardrail script failed",
        );
        if fail_open {
            GuardrailVerdict::Bypass { reason: tag.into() }
        } else {
            GuardrailVerdict::block_unavailable(format!("custom script unavailable ({tag})"), tag)
        }
    }
}

#[async_trait]
impl Guardrail for CustomGuardrail {
    fn name(&self) -> &'static str {
        "custom"
    }

    fn runs_on_output(&self) -> bool {
        self.hook_enabled(GuardrailHookPoint::Output)
    }

    fn runs_on_input(&self) -> bool {
        self.hook_enabled(GuardrailHookPoint::Input)
    }

    fn fails_closed_on_input(&self) -> bool {
        !self.fail_open
    }

    fn fails_closed_on_output(&self) -> bool {
        !self.output_fail_open
    }

    /// The sliding window is the default: content is released as each
    /// window scans clean, with the script's mask written in place where the
    /// relay can ([`Guardrail::rewrites_stream_window`]).
    fn stream_output_policy(&self) -> StreamOutputPolicy {
        match self.stream_processing_mode.as_str() {
            "buffer_full" => StreamOutputPolicy::BufferFull {
                max_buffer_bytes: self.max_buffer_bytes,
                on_exceeded_fail_open: self.on_buffer_exceeded_fail_open,
            },
            // "window" (default) and any unexpected value → sliding window.
            _ => StreamOutputPolicy::Window {
                size_chars: self.window_size,
                overlap_chars: self.window_overlap_size,
                max_buffer_bytes: self.max_buffer_bytes,
                on_exceeded_fail_open: self.on_buffer_exceeded_fail_open,
                hold_tail: false,
            },
        }
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        self.check_input_unmaskable(req).await.verdict
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        self.check_output_unmaskable(resp).await.verdict
    }

    async fn check_input_unmaskable(&self, req: &ChatFormat) -> SegmentsOutcome {
        if !self.hook_enabled(GuardrailHookPoint::Input) {
            return SegmentsOutcome::allow();
        }
        let messages: Vec<ScriptMessage> = req
            .messages
            .iter()
            .map(|m| ScriptMessage {
                role: m.role,
                text: crate::message_scan_text(m),
            })
            .filter(|m| !m.text.is_empty())
            .collect();
        // No early return when there is nothing to scan. A script is a
        // policy over the CALL, not a text matcher: `checkInput` may block
        // on `ctx.model`, on a secret-backed lookup, or unconditionally,
        // and an operator who wrote such a rule expects it to decide a
        // request that happens to carry no text (an argument-less MCP tool
        // call, a transcription with no `prompt`). Running a local sandbox
        // on an empty context is cheap; the remote kinds keep their own
        // empty-text guards, so this costs no provider round-trip.
        let segments: Vec<String> = messages.iter().map(|m| m.text.clone()).collect();
        let text = segments.join("\n");
        let ctx = ScriptContext {
            hook: "input",
            text: &text,
            segments: &segments,
            messages: &messages,
            model: Some(req.model.as_str()),
            secrets: &self.secrets,
        };
        let json = serde_json::to_string(&ctx);
        drop((messages, text));
        self.screen("checkInput", json, &segments, self.fail_open)
            .await
            .release_mask()
    }

    async fn check_output_unmaskable(&self, resp: &ChatResponse) -> SegmentsOutcome {
        if !self.hook_enabled(GuardrailHookPoint::Output) {
            return SegmentsOutcome::allow();
        }
        let text = resp.guardrail_output_text();
        // Same rule as `check_input`: an empty response still gets a
        // verdict. This hook serves the call sites that cannot write a
        // mask back (jobs, passthrough, realtime frames, and the windows of
        // a streaming relay that does not release by window with
        // write-back); the others route a segment moderator through
        // `moderate_output_segments` / `moderate_output_window` instead.
        let messages = [ScriptMessage {
            role: aisix_gateway::Role::Assistant,
            text: text.clone(),
        }];
        let segments = [text.clone()];
        let ctx = ScriptContext {
            hook: "output",
            text: &text,
            segments: &segments,
            messages: &messages,
            model: None,
            secrets: &self.secrets,
        };
        let json = serde_json::to_string(&ctx);
        drop((messages, text));
        self.screen("checkOutput", json, &segments, self.output_fail_open)
            .await
            .release_mask()
    }

    fn refuses_output_without_text(&self) -> bool {
        self.hook_enabled(GuardrailHookPoint::Output)
    }

    /// kind=custom moderates via the segment pass wherever the call site
    /// supports mask write-back, so a script can rewrite content the way
    /// the built-in redacting kinds do.
    fn moderates_segments(&self) -> bool {
        true
    }

    async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
        self.moderate_input_segments_for_model(texts, None).await
    }

    async fn moderate_input_segments_for_model(
        &self,
        texts: &[String],
        model: Option<&str>,
    ) -> SegmentsOutcome {
        self.moderate(texts, None, true, model).await
    }

    async fn moderate_marked_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        self.moderate(texts, Some(marks), input, model)
            .await
            .settle_unwritable(texts, marks)
    }

    /// A response that is no conversation (a transcript) is one message, as in
    /// [`Self::check_output_unmaskable`], however many fields repeat it.
    async fn moderate_joined_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        if input {
            return self
                .moderate_marked_segments(texts, marks, input, model)
                .await;
        }
        if !self.hook_enabled(GuardrailHookPoint::Output) {
            return SegmentsOutcome::allow();
        }
        let empty = [String::new()];
        let segments = if texts.is_empty() { &empty } else { texts };
        let text = segments.join("\n");
        let messages = [ScriptMessage {
            role: aisix_gateway::Role::Assistant,
            text: text.clone(),
        }];
        let ctx = ScriptContext {
            hook: "output",
            text: &text,
            segments,
            messages: &messages,
            model: None,
            secrets: &self.secrets,
        };
        let json = serde_json::to_string(&ctx);
        drop((messages, text));
        let outcome = self
            .screen("checkOutput", json, segments, self.output_fail_open)
            .await;
        if texts.is_empty() {
            // The body has no text to write it to.
            return outcome.release_mask();
        }
        outcome.settle_unwritable(texts, marks)
    }

    async fn moderate_output_segments(&self, texts: &[String]) -> SegmentsOutcome {
        self.moderate(texts, None, false, None).await
    }

    fn rewrites_stream_window(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Compilation
// ---------------------------------------------------------------------------

/// Which hooks a script exports. It checks nothing in the other direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hooks {
    pub input: bool,
    pub output: bool,
}

/// Parse a script, a well-formed ES module or an error, and report the hooks
/// it exports.
///
/// Declaring a module parses it without evaluating it, so validation never
/// runs a line the operator wrote. Used by the chain builder to refuse a
/// script that does not compile; see the module docs for where that refusal
/// is reported.
pub fn validate(script: &str) -> Result<Hooks, CompileError> {
    let runtime = rquickjs::Runtime::new().map_err(|e| CompileError::Engine(e.to_string()))?;
    let context =
        rquickjs::Context::full(&runtime).map_err(|e| CompileError::Engine(e.to_string()))?;
    context.with(|ctx| {
        Module::declare(ctx.clone(), MODULE_NAME, script)
            .catch(&ctx)
            .map_err(|e| CompileError::Syntax(e.to_string()))?;
        Ok(Hooks {
            input: exports(&ctx, "checkInput"),
            output: exports(&ctx, "checkOutput"),
        })
    })
}

/// Whether the declared script exports `name`, asked of the linker: a module
/// that imports it along with a name no script can know fails to link,
/// and the error names the first import missing. Nothing is evaluated.
fn exports(ctx: &rquickjs::Ctx<'_>, name: &str) -> bool {
    let absent = format!("absent_{}", random_uuid().replace('-', "_"));
    let probe = format!("import {{ {name}, {absent} }} from '{MODULE_NAME}';");
    match Module::evaluate(ctx.clone(), format!("{name}-probe"), probe).catch(ctx) {
        Ok(_) => true,
        Err(e) => !e.to_string().contains(&format!("'{name}'")),
    }
}

/// Why a script could not be compiled.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CompileError {
    /// The script is not a well-formed ES module. Carries the engine's own
    /// message, which names the line and column.
    #[error("{0}")]
    Syntax(String),
    /// The engine itself could not be started — not the operator's fault.
    #[error("script engine unavailable: {0}")]
    Engine(String),
}

// ---------------------------------------------------------------------------
// Host surface
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn install_host(
    ctx: &rquickjs::Ctx<'_>,
    http: Arc<reqwest::Client>,
    row_name: String,
    body_cap: usize,
    embedder: crate::GuardrailEmbedderSlot,
    embed_budget: Duration,
) -> Result<(), ScriptFailure> {
    let globals = ctx.globals();

    let fetch_row = row_name.clone();
    let host_fetch = rquickjs::Function::new(
        ctx.clone(),
        rquickjs::function::Async(move |url: String, init: Option<String>| {
            let http = Arc::clone(&http);
            let row = fetch_row.clone();
            async move { Ok::<_, rquickjs::Error>(host_fetch(http, row, url, init, body_cap).await) }
        }),
    )
    .map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostFetch", host_fetch)
        .map_err(|_| ScriptFailure::Engine)?;

    let log_row = row_name.clone();
    let host_log = rquickjs::Function::new(ctx.clone(), move |level: String, message: String| {
        // Operator-authored text at operator-chosen levels. Bounded so a
        // script cannot write an unbounded line into the gateway's log.
        let message = clip(&message);
        match level.as_str() {
            "error" => {
                tracing::error!(guardrail_name = %log_row, "custom guardrail script: {message}")
            }
            "warn" => {
                tracing::warn!(guardrail_name = %log_row, "custom guardrail script: {message}")
            }
            "debug" => {
                tracing::debug!(guardrail_name = %log_row, "custom guardrail script: {message}")
            }
            _ => tracing::info!(guardrail_name = %log_row, "custom guardrail script: {message}"),
        }
    })
    .map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostLog", host_log)
        .map_err(|_| ScriptFailure::Engine)?;

    let host_hmac = rquickjs::Function::new(
        ctx.clone(),
        |alg: String, key: String, key_encoding: String, data: String, out: String| {
            crypto_envelope(
                hmac_hex(&alg, &key, &key_encoding, &data, &out),
                format!(
                    "crypto.hmac: unsupported alg {alg:?}, or a key that is not valid {key_encoding}"
                ),
            )
        },
    )
    .map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostHmac", host_hmac)
        .map_err(|_| ScriptFailure::Engine)?;

    let host_hash =
        rquickjs::Function::new(ctx.clone(), |alg: String, data: String, out: String| {
            crypto_envelope(
                hash_hex(&alg, data.as_bytes(), &out),
                format!("crypto.hash: unsupported alg {alg:?}"),
            )
        })
        .map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostHash", host_hash)
        .map_err(|_| ScriptFailure::Engine)?;

    let host_base64 = rquickjs::Function::new(ctx.clone(), |mode: String, data: String| {
        use base64::Engine as _;
        match mode.as_str() {
            "decode" => crypto_envelope(
                base64::engine::general_purpose::STANDARD
                    .decode(data.as_bytes())
                    .ok()
                    .and_then(|b| String::from_utf8(b).ok()),
                "crypto.base64Decode: not valid base64, or not valid UTF-8 once decoded".to_owned(),
            ),
            _ => crypto_envelope(
                Some(base64::engine::general_purpose::STANDARD.encode(data.as_bytes())),
                String::new(),
            ),
        }
    })
    .map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostBase64", host_base64)
        .map_err(|_| ScriptFailure::Engine)?;

    let host_uuid =
        rquickjs::Function::new(ctx.clone(), random_uuid).map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostUuid", host_uuid)
        .map_err(|_| ScriptFailure::Engine)?;

    let embed_row = row_name.clone();
    let host_embed = rquickjs::Function::new(
        ctx.clone(),
        rquickjs::function::Async(move |model: String, texts_json: String| {
            let embedder = embedder.clone();
            let row = embed_row.clone();
            let budget = embed_budget;
            async move {
                Ok::<_, rquickjs::Error>(host_embed(embedder, row, model, texts_json, budget).await)
            }
        }),
    )
    .map_err(|_| ScriptFailure::Engine)?;
    globals
        .set("__hostEmbed", host_embed)
        .map_err(|_| ScriptFailure::Engine)?;

    ctx.eval::<(), _>(PRELUDE)
        .catch(ctx)
        .map_err(|_| ScriptFailure::Engine)?;
    Ok(())
}

/// HMAC over `data`, keyed by `key` read as `key_encoding`, rendered as
/// `out`. The key encoding matters: a signing chain (AWS SigV4) uses one
/// HMAC's raw output as the next one's key.
/// Wrap a crypto result the way `fetch` and `embed` wrap theirs: the
/// prelude turns an `error` envelope into a thrown exception.
///
/// Failing loudly matters more here than anywhere else in the host
/// surface. A silent empty string is indistinguishable from a real digest,
/// and in a signing chain it seeds the next step with an empty key and
/// still produces a plausible-looking result.
fn crypto_envelope(value: Option<String>, error: String) -> String {
    let result = match value {
        Some(v) => CryptoResult {
            error: None,
            value: v,
        },
        None => CryptoResult {
            error: Some(error),
            value: String::new(),
        },
    };
    serde_json::to_string(&result).unwrap_or_else(|_| r#"{"error":"crypto failed"}"#.to_owned())
}

#[derive(serde::Serialize)]
struct CryptoResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    value: String,
}

fn hmac_hex(alg: &str, key: &str, key_encoding: &str, data: &str, out: &str) -> Option<String> {
    use aws_lc_rs::hmac;
    let key_bytes: Vec<u8> = match key_encoding {
        "hex" => hex::decode(key).ok()?,
        "base64" => {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.decode(key).ok()?
        }
        _ => key.as_bytes().to_vec(),
    };
    let alg = match alg {
        "sha1" => hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY,
        "sha256" => hmac::HMAC_SHA256,
        _ => return None,
    };
    let tag = hmac::sign(&hmac::Key::new(alg, &key_bytes), data.as_bytes());
    Some(encode_digest(tag.as_ref(), out))
}

fn hash_hex(alg: &str, data: &[u8], out: &str) -> Option<String> {
    use aws_lc_rs::digest;
    let alg = match alg {
        "sha1" => &digest::SHA1_FOR_LEGACY_USE_ONLY,
        "sha256" => &digest::SHA256,
        _ => return None,
    };
    Some(encode_digest(digest::digest(alg, data).as_ref(), out))
}

/// A version 4 UUID drawn from the crypto module's random generator.
fn random_uuid() -> String {
    let mut bytes = [0u8; 16];
    aws_lc_rs::rand::fill(&mut bytes).expect("the crypto module's random generator");
    uuid::Builder::from_random_bytes(bytes)
        .into_uuid()
        .to_string()
}

fn encode_digest(digest: &[u8], out: &str) -> String {
    match out {
        "base64" => {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.encode(digest)
        }
        _ => hex::encode(digest),
    }
}

/// Embed on the script's behalf through the gateway's own dispatcher, so a
/// semantic screen can use the environment's configured embedding model
/// rather than a second set of credentials the operator has to manage.
async fn host_embed(
    embedder: crate::GuardrailEmbedderSlot,
    row_name: String,
    model: String,
    texts_json: String,
    budget: Duration,
) -> String {
    let Some(embedder) = embedder.get().cloned() else {
        return embed_error("no embedding dispatcher available in this build".to_owned());
    };
    let texts: Vec<String> = match serde_json::from_str(&texts_json) {
        Ok(t) => t,
        Err(e) => return embed_error(format!("invalid texts argument: {e}")),
    };
    drop(texts_json);
    // The script names the model by alias — `aisix.embed(name, texts)` is
    // the whole surface — so there is no id spelling to pass here.
    let started = Instant::now();
    let open = tokio::sync::Semaphore::new(crate::MAX_CONCURRENT_CALLS);
    let embedded = embedder
        .embed(&model, None, &texts, false, budget, &open)
        .await;
    match embedded.and_then(|e| e.vectors.into_iter().collect::<Result<Vec<_>, _>>()) {
        Ok(vectors) => serde_json::to_string(&EmbedResult {
            error: None,
            vectors,
        })
        .unwrap_or_else(|e| embed_error(e.to_string())),
        Err(EmbedError {
            failure,
            error,
            model: resolved,
        }) => {
            tracing::warn!(
                guardrail_name = %row_name,
                model = %resolved.as_deref().unwrap_or(&model),
                failure = ?failure,
                error = error.as_deref(),
                elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                "custom guardrail embed failed"
            );
            embed_error(format!("{failure:?}"))
        }
    }
}

fn embed_error(message: String) -> String {
    serde_json::to_string(&EmbedResult {
        error: Some(message),
        vectors: Vec::new(),
    })
    .unwrap_or_else(|_| r#"{"error":"embed failed"}"#.to_owned())
}

#[derive(serde::Serialize)]
struct EmbedResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    vectors: Vec<Vec<f32>>,
}

/// Perform one outbound request on the script's behalf and encode the result
/// as the JSON the prelude turns into a `Response`.
///
/// The destination is deliberately unconstrained: the script is written by
/// the operator and runs in the operator's own network, so there is no
/// boundary here for the gateway to police. The one bound is the response
/// body, capped at the script's own memory ceiling — anything larger could
/// not be handed to the script regardless.
async fn host_fetch(
    http: Arc<reqwest::Client>,
    row_name: String,
    url: String,
    init: Option<String>,
    body_cap: usize,
) -> String {
    // By value: its text, the request body included, is not kept until the
    // answer.
    let init: FetchInit = match init {
        None => FetchInit::default(),
        Some(raw) if raw == "null" => FetchInit::default(),
        Some(raw) => match serde_json::from_str(&raw) {
            Ok(parsed) => parsed,
            Err(e) => return fetch_error(format!("invalid fetch options: {e}")),
        },
    };

    let method = match reqwest::Method::from_bytes(init.method.as_bytes()) {
        Ok(m) => m,
        Err(_) => return fetch_error(format!("invalid method: {}", init.method)),
    };
    let mut request = crate::request_client(&http).request(method, &url);
    for (name, value) in &init.headers {
        request = request.header(name, value);
    }
    if let Some(body) = init.body {
        request = request.body(body);
    }

    let mut response = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            // Never the full URL: scripts commonly build it from a secret
            // (`${base}/scan?key=${ctx.secrets.SCAN_KEY}`), and this line
            // goes to the operator's log. So does what the script is told,
            // when it does not catch it.
            let (e, target) = (e.without_url(), redact_url(&url));
            tracing::warn!(
                guardrail_name = %row_name,
                target = %target,
                error = %crate::error_chain(&e),
                "custom guardrail fetch failed",
            );
            return fetch_error(format!("{e} ({target})"));
        }
    };

    let status = response.status();
    let headers: BTreeMap<String, String> = response
        .headers()
        .iter()
        .filter_map(|(k, v)| {
            v.to_str()
                .ok()
                .map(|v| (k.as_str().to_owned(), v.to_owned()))
        })
        .collect();
    let (body, complete) = crate::read_body_capped(&mut response, body_cap, &row_name).await;
    if !complete {
        // As a script's `fetch` anywhere else: half an answer must not read
        // as one that found nothing.
        return fetch_error("response body ended early".to_owned());
    }
    if body.len() >= body_cap {
        // Reported rather than handed over: a truncated body makes
        // `resp.json()` throw a parse error that reads like a bug in the
        // script, when the cause is the size limit.
        tracing::warn!(guardrail_name = %row_name, cap = body_cap, "custom guardrail fetch body hit the cap");
        return fetch_error(format!(
            "response body exceeded {body_cap} bytes (a quarter of max_memory_bytes)"
        ));
    }

    serde_json::to_string(&FetchResult {
        error: None,
        status: status.as_u16(),
        ok: status.is_success(),
        headers,
        body,
    })
    .unwrap_or_else(|e| fetch_error(e.to_string()))
}

/// Text a script wrote, bounded for a log line.
fn clip(text: &str) -> &str {
    text.char_indices()
        .nth(2048)
        .map_or(text, |(at, _)| &text[..at])
}

/// Scheme, authority and path only — the query string is where a
/// script-built URL carries its credential.
fn redact_url(url: &str) -> String {
    match reqwest::Url::parse(url) {
        Ok(u) => format!("{}://{}{}", u.scheme(), u.authority(), u.path()),
        Err(_) => "<unparsable url>".to_owned(),
    }
}

fn fetch_error(message: String) -> String {
    serde_json::to_string(&FetchResult {
        error: Some(message),
        status: 0,
        ok: false,
        headers: BTreeMap::new(),
        body: String::new(),
    })
    .unwrap_or_else(|_| r#"{"error":"fetch failed"}"#.to_owned())
}

/// What a failed queued job threw, as a caught throw reads; the engine's
/// fixed text when the runtime no longer holds it.
fn job_exception(ctx: &rquickjs::Ctx<'_>, err: &rquickjs::JobError) -> String {
    match err.into_value(ctx) {
        Ok(value) => match value.clone().into_exception() {
            Some(exception) => rquickjs::CaughtError::Exception(exception).to_string(),
            None => rquickjs::CaughtError::Value(value).to_string(),
        },
        Err(_) => err.to_string(),
    }
}

/// Classify a raised error. The interrupt handler aborts with an
/// UNCATCHABLE exception, which arrives here looking like any other throw
/// — so a script that burned its budget in a tight loop would be filed
/// under `custom_script_error` and an operator filtering on
/// `custom_timeout` would never see it. The deadline separates them.
fn threw(
    row_name: &str,
    stage: &str,
    err: impl std::fmt::Display,
    deadline: Instant,
) -> ScriptFailure {
    if Instant::now() >= deadline {
        tracing::warn!(guardrail_name = %row_name, stage = %stage, "custom guardrail script exceeded its budget");
        return ScriptFailure::Timeout;
    }
    let err = err.to_string();
    tracing::warn!(guardrail_name = %row_name, stage = %stage, error = %clip(&err), "custom guardrail script threw");
    // The context is JSON the gateway wrote, so only its size can fail it.
    // Elsewhere the engine says so, or throws `null` when it has no room left
    // for an error either.
    if stage == "context" || err.contains("out of memory") || err.contains("Null\"null\"") {
        return ScriptFailure::OutOfMemory;
    }
    ScriptFailure::Threw
}

// ---------------------------------------------------------------------------
// Wire shapes
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
struct ScriptContext<'a> {
    hook: &'static str,
    text: &'a str,
    /// The text slots this hook is scanning, in the order the caller will
    /// substitute them back. A masking script returns a replacement per
    /// slot; a detection-only one can ignore them and read `text`.
    segments: &'a [String],
    messages: &'a [ScriptMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    secrets: &'a BTreeMap<String, String>,
}

#[derive(serde::Serialize)]
struct ScriptMessage {
    /// Serialises to the same lowercase strings the caller sent.
    role: aisix_gateway::Role,
    text: String,
}

#[derive(serde::Deserialize)]
struct ScriptVerdict<'a> {
    action: String,
    /// Unread until the action calls for it, `reason` and `reason_code` for
    /// the log alone: what is wrong with them does not undo the decision.
    #[serde(default, borrow)]
    reason: Option<&'a serde_json::value::RawValue>,
    #[serde(default, borrow)]
    reason_code: Option<&'a serde_json::value::RawValue>,
    /// `action: "mask"` only: the rewritten segments, positionally aligned
    /// with `ctx.segments`. The whole point of aligning them is that the
    /// caller can substitute slot for slot.
    #[serde(default, borrow)]
    segments: Option<&'a serde_json::value::RawValue>,
}

/// A `reason` or `reason_code` as text: a string as it is, anything else, or
/// a string cut inside a surrogate pair, as the JSON it was written in.
fn reason_text(raw: &serde_json::value::RawValue) -> String {
    serde_json::from_str(raw.get()).unwrap_or_else(|_| clip(raw.get()).to_owned())
}

#[derive(serde::Deserialize)]
struct FetchInit {
    #[serde(default = "default_method")]
    method: String,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    body: Option<String>,
}

impl Default for FetchInit {
    fn default() -> Self {
        Self {
            method: default_method(),
            headers: BTreeMap::new(),
            body: None,
        }
    }
}

fn default_method() -> String {
    "GET".to_owned()
}

#[derive(serde::Serialize)]
struct FetchResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    status: u16,
    ok: bool,
    headers: BTreeMap<String, String>,
    body: String,
}

/// What one hook invocation decided, before it is mapped onto the verdict
/// the call site can actually express.
enum ScriptOutcome {
    /// The module exports no such hook — one script may cover a single
    /// direction, so this is an Allow rather than a misconfiguration.
    NotExported,
    Allow,
    Block(GuardrailVerdict),
    /// Rewrite the scanned slots. Only a call site that substitutes text
    /// back can honor this; the others turn it into a Block.
    Mask {
        segments: Vec<String>,
    },
}

/// Failure cause buckets. `bypass_tag()` maps to the strings stored in
/// `usage_events.guardrail_bypassed_reason`, the `error_type` label on
/// `aisix_guardrail_latency_seconds`, and — since AISIX-Cloud#1365 — the
/// `error_type` of a fail-closed `blocked_unavailable` audit hit. Changing
/// them is a breaking change for operators who filter on these values.
///
/// The three script-authoring mistakes are separate buckets on purpose.
/// They collapse to one caller-facing outcome (fail-closed refusal), so
/// the tag is the only thing that tells an operator watching a dashboard
/// WHICH mistake their script is making — "you returned an action I do not
/// know" and "you returned nothing at all" need different fixes, and
/// neither is "your screening service is down".
#[derive(Debug)]
enum ScriptFailure {
    /// The wall-clock budget elapsed, or the interrupt handler fired.
    Timeout,
    /// The script raised, or the module body did.
    Threw,
    /// The content handed to the script, with what the script made of it,
    /// did not fit in `max_memory_bytes`. Distinct from [`Self::Threw`]
    /// because the script may be fine: a larger limit is the fix.
    OutOfMemory,
    /// The hook stated a decision, but not one this kind understands —
    /// `{action: "permit"}`. Almost always a vocabulary slip.
    UnknownAction,
    /// The hook stated no decision at all: no `return`, `undefined`,
    /// `null`, or an object with no `action` field. Distinct from
    /// [`Self::UnknownAction`] because the fix is different — the script
    /// fell off an unhandled path rather than typing the wrong word.
    NoVerdict,
    /// The hook returned something that is not a verdict object at all (a
    /// string, a number, an array), or a verdict this kind cannot carry
    /// out (a `mask` with no segments, or the wrong number of them).
    BadVerdict,
    /// The engine could not be started, or the host surface not installed.
    Engine,
}

impl ScriptFailure {
    fn bypass_tag(&self) -> &'static str {
        match self {
            Self::Timeout => "custom_timeout",
            Self::Threw => "custom_script_error",
            Self::OutOfMemory => "custom_out_of_memory",
            Self::UnknownAction => "custom_unknown_action",
            Self::NoVerdict => "custom_no_verdict",
            Self::BadVerdict => "custom_bad_verdict",
            Self::Engine => "custom_engine_error",
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::{ChatFormat, ChatMessage};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn config(script: &str) -> CustomConfig {
        CustomConfig {
            script: script.to_owned(),
            secrets: BTreeMap::new(),
            timeout_ms: 2_000,
            max_memory_bytes: 16 * 1024 * 1024,
            stream_processing_mode: "window".to_owned(),
            window_size: 10_000,
            window_overlap_size: 256,
            max_buffer_bytes: 262_144,
            on_buffer_exceeded: "fail_closed".to_owned(),
            output_fail_open: false,
        }
    }

    fn guardrail(cfg: &CustomConfig, fail_open: bool) -> CustomGuardrail {
        CustomGuardrail::new(
            "row",
            cfg,
            GuardrailHookPoint::Both,
            fail_open,
            crate::GuardrailEmbedderSlot::none(),
        )
        .expect("script compiles")
    }

    fn request(text: &str) -> ChatFormat {
        ChatFormat::new("gpt-4o", vec![ChatMessage::user(text)])
    }

    #[test]
    fn validate_rejects_a_syntax_error_with_the_engine_message() {
        let err = validate("export async function checkInput(ctx) { return {").unwrap_err();
        assert!(
            matches!(err, CompileError::Syntax(ref m) if m.contains(MODULE_NAME)),
            "syntax error should name the module: {err:?}",
        );
    }

    #[test]
    fn validate_accepts_a_well_formed_module_without_running_it() {
        // The module body would throw if it were evaluated. Validation must
        // parse only, so a row still builds and the throw surfaces per
        // request under the fail-open policy rather than at config-apply.
        validate("throw new Error('boom'); export function checkInput() {}")
            .expect("parses without evaluating");
    }

    /// A script may cover one direction; one that covers neither checks
    /// nothing, and loads with a warning.
    #[tokio::test]
    async fn a_script_without_a_hook_is_warned_about() {
        use crate::call_error::testing::*;
        for (script, input, output) in [
            ("export function checkInput() {}", true, false),
            ("export const checkOutput = async () => {};", false, true),
            (
                "const f = () => {}; export { f as checkInput };",
                true,
                false,
            ),
            (
                "function checkInput() {} export const helper = 1;",
                false,
                false,
            ),
            ("throw new Error('boom');", false, false),
        ] {
            assert_eq!(validate(script), Ok(Hooks { input, output }), "{script}");
            let logged = capture_logs(|| async {
                guardrail(&config(script), false);
            })
            .await;
            let warned = logged.contains("exports neither checkInput nor checkOutput");
            assert_eq!(warned, !input && !output, "{script}");
        }
    }

    /// A transcript is one message however many fields repeat it, and one
    /// empty message when nothing was said.
    #[tokio::test]
    async fn a_joined_response_is_one_message() {
        let cfg = config(
            "export function checkOutput(ctx) { \
               return ctx.messages.length === 1 && ctx.messages[0].text.includes('first') \
                 ? { action: 'block' } : { action: 'none' }; }",
        );
        let g = guardrail(&cfg, false);
        let check = async |texts: &[&str]| {
            let texts: Vec<String> = texts.iter().map(|t| (*t).to_owned()).collect();
            let mark = SegmentMark {
                role: crate::SegmentRole::Rewritable,
                in_latest_turn: true,
                signed: false,
                message: crate::MessageRef::default(),
            };
            let marks = vec![mark; texts.len()];
            g.moderate_joined_segments(&texts, &marks, false, None)
                .await
        };
        assert!(check(&["first last", "first", "last"])
            .await
            .verdict
            .is_block());
        assert_eq!(check(&["last"]).await, SegmentsOutcome::allow());
        // Reading the last message of an empty transcript must not throw.
        let cfg = config(
            "export function checkOutput(ctx) { \
               return ctx.messages.at(-1).text + ctx.segments[0] === '' \
                 ? { action: 'none' } : { action: 'block' }; }",
        );
        let out = guardrail(&cfg, false)
            .moderate_joined_segments(&[], &[], false, None)
            .await;
        assert_eq!(out, SegmentsOutcome::allow());
    }

    #[tokio::test]
    async fn allow_verdict_passes() {
        let cfg = config("export function checkInput() { return { action: 'none' }; }");
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert!(matches!(verdict, GuardrailVerdict::Allow), "{verdict:?}");
    }

    #[tokio::test]
    async fn block_verdict_composes_reason_without_leaking_scanned_text() {
        let cfg = config(
            "export function checkInput(ctx) {
               return ctx.text.includes('bomb')
                 ? { action: 'block', reason_code: 'weapons', reason: 'policy hit' }
                 : { action: 'none' };
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("a bomb")).await;
        let GuardrailVerdict::Block {
            reason,
            unavailable,
            ..
        } = verdict
        else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("weapons"), "{reason}");
        assert!(reason.contains("policy hit"), "{reason}");
        assert!(reason.contains("row: row"), "{reason}");
        assert!(
            unavailable.is_none(),
            "a content decision is not an availability failure",
        );
    }

    /// A script's verdict is a decision about the CALL, not a text match,
    /// so it must be consulted even when the request carries nothing to
    /// scan. This is the bug that let an MCP `tools/call` with
    /// `"arguments": {}` — and an audio upload with no `prompt` — execute
    /// under an unconditional block rule.
    #[tokio::test]
    async fn empty_input_still_reaches_the_script() {
        let cfg = config("export function checkInput() { return { action: 'block' }; }");
        let g = guardrail(&cfg, false);
        for req in [
            request(""),
            ChatFormat::new("gpt-4o", vec![]),
            ChatFormat::new("gpt-4o", vec![ChatMessage::user(""), ChatMessage::user("")]),
        ] {
            let verdict = g.check_input(&req).await;
            assert!(
                matches!(verdict, GuardrailVerdict::Block { .. }),
                "an unconditional block must fire with no text to scan: {verdict:?}",
            );
        }
    }

    /// The segment hook — the path the MCP and LLM families take for a
    /// segment-moderating member — has the same obligation with zero slots.
    #[tokio::test]
    async fn empty_segment_list_still_reaches_the_script() {
        let cfg = config("export function checkInput() { return { action: 'block' }; }");
        let outcome = guardrail(&cfg, false).moderate_input_segments(&[]).await;
        assert!(
            matches!(outcome.verdict, GuardrailVerdict::Block { .. }),
            "{:?}",
            outcome.verdict,
        );
    }

    /// `ctx.model` means the same thing on both input passes: the model the
    /// request addressed. The segment pass is the only one the chat,
    /// responses and messages endpoints run a script through.
    #[tokio::test]
    async fn both_input_passes_expose_the_addressed_model() {
        let cfg = config(
            "export function checkInput(ctx) {
               return ctx.model === 'gpt-4o' ? { action: 'block' } : { action: 'none' };
             }",
        );
        let g = guardrail(&cfg, false);
        let checked = g.check_input(&request("hi")).await;
        assert!(
            matches!(checked, GuardrailVerdict::Block { .. }),
            "{checked:?}"
        );
        let segmented = g
            .moderate_input_segments_for_model(&["hi".to_owned()], Some("gpt-4o"))
            .await;
        assert!(
            matches!(segmented.verdict, GuardrailVerdict::Block { .. }),
            "{:?}",
            segmented.verdict,
        );
    }

    /// The other half of the same rule: a script that DOES look at the text
    /// must still see an empty context as a clean one, so removing the
    /// short-circuit cannot turn "no text" into a spurious block.
    #[tokio::test]
    async fn empty_input_allows_a_text_matching_script() {
        let cfg = config(
            "export function checkInput(ctx) {
               return ctx.text.includes('bomb') ? { action: 'block' } : { action: 'none' };
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("")).await;
        assert!(matches!(verdict, GuardrailVerdict::Allow), "{verdict:?}");
    }

    #[tokio::test]
    async fn empty_output_still_reaches_the_script() {
        let cfg = config("export function checkOutput() { return { action: 'block' }; }");
        let resp = aisix_gateway::ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: String::new(),
            model: "gpt-4o".into(),
            message: aisix_gateway::ChatMessage::assistant(String::new()),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::default(),
            service_tier: None,
        };
        let verdict = guardrail(&cfg, false).check_output(&resp).await;
        assert!(
            matches!(verdict, GuardrailVerdict::Block { .. }),
            "{verdict:?}",
        );
    }

    #[tokio::test]
    async fn a_hook_the_module_does_not_export_allows() {
        let cfg = config("export function checkOutput() { return { action: 'block' }; }");
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert!(matches!(verdict, GuardrailVerdict::Allow), "{verdict:?}");
    }

    #[tokio::test]
    async fn a_throwing_script_blocks_when_fail_closed() {
        let cfg = config("export function checkInput() { throw new Error('boom'); }");
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert_eq!(unavailable.as_deref(), Some("custom_script_error"));
    }

    #[tokio::test]
    async fn a_throwing_script_bypasses_when_fail_open() {
        let cfg = config("export function checkInput() { throw new Error('boom'); }");
        let verdict = guardrail(&cfg, true).check_input(&request("hello")).await;
        let GuardrailVerdict::Bypass { reason } = verdict else {
            panic!("expected Bypass, got {verdict:?}");
        };
        assert_eq!(reason, "custom_script_error");
    }

    #[tokio::test]
    async fn a_detached_job_that_exhausts_the_budget_is_a_timeout_not_an_allow() {
        // The hook returns a verdict, but a job it queued spins past the
        // deadline. The engine cancels the hook, so the verdict never arrives.
        let mut cfg = config(
            "export async function checkInput() {
                 const p = Promise.resolve();
                 p.then(() => { while (true) {} });
                 await p;
                 await null;
                 return { action: 'none' };
             }",
        );
        cfg.timeout_ms = 200;
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert_eq!(unavailable.as_deref(), Some("custom_timeout"));
    }

    /// A failed job's log line names what it threw, not only that it did.
    #[tokio::test]
    async fn a_failed_job_reads_as_what_it_threw() {
        let runtime = rquickjs::AsyncRuntime::new().unwrap();
        let context = rquickjs::AsyncContext::full(&runtime).await.unwrap();
        let err = context
            .async_with(async |ctx| {
                let _: rquickjs::Value<'_> = ctx
                    .eval("queueMicrotask(() => { throw new Error('boom'); }); Promise.resolve()")
                    .unwrap();
                let p: rquickjs::Promise<'_> =
                    ctx.eval("Promise.resolve().then(() => null)").unwrap();
                let _ = p.into_future::<rquickjs::Value<'_>>().await;
            })
            .await
            .expect_err("the queued job throws");
        let thrown = context.with(|ctx| super::job_exception(&ctx, &err)).await;
        assert!(thrown.contains("boom"), "{thrown}");
    }

    #[tokio::test]
    async fn a_queued_microtask_that_throws_fails_the_hook() {
        // Unlike a promise callback, a microtask's throw is not settled into
        // a promise: it fails the job, which cancels the hook mid-await.
        let cfg = config(
            "export async function checkInput() {
                 queueMicrotask(() => { throw new Error('boom'); });
                 await null;
                 return { action: 'none' };
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert_eq!(unavailable.as_deref(), Some("custom_script_error"));
    }

    #[tokio::test]
    async fn a_verdict_that_is_not_a_verdict_is_a_failure_not_an_allow() {
        // Returning nothing must not read as "allow" — that would let a
        // buggy script silently disable the policy it implements.
        let cfg = config("export function checkInput() { return 42; }");
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert_eq!(unavailable.as_deref(), Some("custom_bad_verdict"));
    }

    #[tokio::test]
    async fn an_unknown_action_is_a_failure() {
        let cfg = config("export function checkInput() { return { action: 'maybe' }; }");
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        // Its own tag, not the catch-all: the operator's mistake is a word,
        // and the tag is what tells them so from a dashboard.
        assert_eq!(unavailable.as_deref(), Some("custom_unknown_action"));
    }

    #[tokio::test]
    async fn allow_is_accepted_as_a_synonym_of_none() {
        // The word an operator reaches for first. It used to land in the
        // unknown-action arm, which — under the fail-closed default — meant
        // a one-word slip refused EVERY request with the same 422 a
        // correctly-firing policy produces.
        let cfg = config("export function checkInput() { return { action: 'allow' }; }");
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert!(
            matches!(verdict, GuardrailVerdict::Allow),
            "expected Allow, got {verdict:?}"
        );
    }

    #[tokio::test]
    async fn the_action_vocabulary_stays_closed() {
        // `allow` is a synonym, not the start of a synonym list: anything
        // else is still reported as the authoring mistake it is, rather
        // than guessed at.
        for word in ["pass", "ok", "permit", "deny", "reject", "safe"] {
            let cfg = config(&format!(
                "export function checkInput() {{ return {{ action: '{word}' }}; }}"
            ));
            let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
            let GuardrailVerdict::Block { unavailable, .. } = verdict else {
                panic!("expected Block for {word}, got {verdict:?}");
            };
            assert_eq!(
                unavailable.as_deref(),
                Some("custom_unknown_action"),
                "{word}"
            );
        }
    }

    #[tokio::test]
    async fn a_hook_that_decides_nothing_is_its_own_failure_mode() {
        // All four are "the script stated no decision", which is a
        // different fix from "the script typed the wrong word" — so it is
        // a different tag, even though both refuse the request.
        for body in [
            "return;",
            "",
            "return null;",
            "return {};",
            "return { reason: 'oops' };",
        ] {
            let cfg = config(&format!("export function checkInput() {{ {body} }}"));
            let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
            let GuardrailVerdict::Block { unavailable, .. } = verdict else {
                panic!("expected Block for {body:?}, got {verdict:?}");
            };
            assert_eq!(
                unavailable.as_deref(),
                Some("custom_no_verdict"),
                "{body:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_script_fault_still_fails_closed_and_never_reads_as_an_allow() {
        // The fix is about how the refusal is REPORTED, not about whether
        // it happens: a hook that produced no usable verdict has screened
        // nothing, and reading that as consent is the open door
        // `fail_open: false` exists to close.
        for body in ["return { action: 'allowed' };", "return;", "return 'none';"] {
            let cfg = config(&format!("export function checkInput() {{ {body} }}"));
            let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
            assert!(
                matches!(verdict, GuardrailVerdict::Block { .. }),
                "{body:?} must refuse, got {verdict:?}"
            );
            // ...and it is still a fail-OPEN row's decision to let it pass,
            // reported as a bypass rather than as an allow.
            let verdict = guardrail(&cfg, true).check_input(&request("hello")).await;
            assert!(
                matches!(verdict, GuardrailVerdict::Bypass { .. }),
                "{body:?} must bypass when fail_open, got {verdict:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_runaway_loop_is_cut_by_the_interrupt_handler() {
        // The outer wall-clock timeout cannot catch this: a tight loop
        // never yields to the executor.
        let mut cfg = config("export function checkInput() { for (;;) {} }");
        cfg.timeout_ms = 200;
        let started = Instant::now();
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "should not hang"
        );
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        // The interrupt raises an uncatchable exception that otherwise
        // reads as an ordinary throw; it must still be filed as a timeout
        // so an operator filtering on that tag sees CPU exhaustion too.
        assert_eq!(unavailable.as_deref(), Some("custom_timeout"));
    }

    #[tokio::test]
    async fn a_hung_call_is_cut_by_the_wall_clock_budget() {
        // The mirror case: the script is parked on a pending response, so
        // the interrupt handler never runs and only the outer timeout fires.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/scan"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(30)))
            .mount(&upstream)
            .await;
        let mut cfg = config(&format!(
            "export async function checkInput(ctx) {{
               await fetch('{}/scan', {{ method: 'POST', body: ctx.text }});
               return {{ action: 'none' }};
             }}",
            upstream.uri(),
        ));
        cfg.timeout_ms = 300;
        let started = Instant::now();
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "should not hang"
        );
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert_eq!(unavailable.as_deref(), Some("custom_timeout"));
    }

    #[tokio::test]
    async fn the_script_reaches_a_real_service_and_uses_its_answer() {
        // The whole point of the kind: an adapter written inside the
        // gateway, talking to a service with its own protocol.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/scan"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "outcome": { "deny": true, "rule": "R-17" }
            })))
            .mount(&upstream)
            .await;
        let cfg = config(&format!(
            "export async function checkInput(ctx) {{
               const resp = await fetch('{}/scan', {{
                 method: 'POST',
                 headers: {{ 'content-type': 'application/json', 'x-api-key': ctx.secrets.SCAN_KEY }},
                 body: JSON.stringify({{ text: ctx.text }}),
               }});
               if (!resp.ok) {{ throw new Error('screening unavailable: ' + resp.status); }}
               const body = await resp.json();
               return body.outcome.deny
                 ? {{ action: 'block', reason_code: body.outcome.rule }}
                 : {{ action: 'none' }};
             }}",
            upstream.uri(),
        ));
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("R-17"), "{reason}");
    }

    #[tokio::test]
    async fn secrets_reach_the_script_and_the_wire() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path("/whoami"))
            .and(wiremock::matchers::header("x-api-key", "sk-live-42"))
            .respond_with(ResponseTemplate::new(204))
            .mount(&upstream)
            .await;
        let mut cfg = config(&format!(
            "export async function checkInput(ctx) {{
               const resp = await fetch('{}/whoami', {{ headers: {{ 'x-api-key': ctx.secrets.SCAN_KEY }} }});
               return resp.status === 204 ? {{ action: 'none' }} : {{ action: 'block' }};
             }}",
            upstream.uri(),
        ));
        cfg.secrets
            .insert("SCAN_KEY".to_owned(), "sk-live-42".to_owned());
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert!(
            matches!(verdict, GuardrailVerdict::Allow),
            "the mock only answers 204 when the secret arrived: {verdict:?}",
        );
    }

    #[tokio::test]
    async fn a_failed_call_is_catchable_by_the_script() {
        // fetch rejects rather than returning a sentinel, so an operator
        // can decide their own policy for an unreachable service.
        let cfg = config(
            "export async function checkInput(ctx) {
               try {
                 await fetch('http://127.0.0.1:1/nope');
                 return { action: 'none' };
               } catch (e) {
                 return { action: 'block', reason_code: 'screening_down' };
               }
             }",
        );
        let verdict = guardrail(&cfg, true).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("screening_down"), "{reason}");
    }

    #[tokio::test]
    async fn no_state_survives_between_invocations() {
        // A fresh sandbox per call is what makes one request unable to
        // influence the next.
        let cfg = config(
            "globalThis.seen = (globalThis.seen || 0) + 1;
             export function checkInput() {
               return globalThis.seen === 1 ? { action: 'none' } : { action: 'block' };
             }",
        );
        let g = guardrail(&cfg, false);
        for _ in 0..3 {
            let verdict = g.check_input(&request("hello")).await;
            assert!(matches!(verdict, GuardrailVerdict::Allow), "{verdict:?}");
        }
    }

    // --- parity with the built-in kinds -----------------------------------
    //
    // Each of these re-implements, in a script, something a built-in kind
    // does natively. They are the standing check that the kind stays a
    // superset rather than drifting into a half-feature.

    #[tokio::test]
    async fn a_script_can_rewrite_content_the_way_the_redacting_kinds_do() {
        // kind=pii / presidio / lakera parity: mask spans in place.
        let cfg = config(
            "export function checkInput(ctx) {
               const out = ctx.segments.map(s => s.replace(/\\d{3}-\\d{2}-\\d{4}/g, '<SSN>'));
               const hits = ctx.segments.length - out.filter((s, i) => s === ctx.segments[i]).length;
               if (hits === 0) return { action: 'none' };
               return { action: 'mask', segments: out, counts: { US_SSN: hits } };
             }",
        );
        let outcome = guardrail(&cfg, false)
            .moderate_input_segments(&["my ssn is 123-45-6789".to_owned(), "hello".to_owned()])
            .await;
        assert!(matches!(outcome.verdict, GuardrailVerdict::Allow));
        assert_eq!(
            outcome.masked.as_deref(),
            Some(["my ssn is <SSN>".to_owned(), "hello".to_owned()].as_slice()),
        );
        assert_eq!(outcome.counts.get("custom"), Some(&1));
        assert!(!outcome.counts.contains_key("US_SSN"));
    }

    #[tokio::test]
    async fn the_last_message_is_the_latest_one() {
        use crate::SegmentRole::{Rewritable, ScanOnly, Unwritable};
        let cfg = config(
            "const f = (ctx) => {
               const want = ['thought,hi,the latest message', 'hi,the latest message,thought,4711,lookup'];
               const got = [ctx.messages.map(m => m.text).join(), ctx.segments.join()];
               return got.join('|') === want.join('|') && ctx.text === ctx.segments.join('\\n')
                 ? { action: 'none' } : { action: 'block' };
             };
             export { f as checkInput, f as checkOutput };",
        );
        let texts = ["hi", "the latest message", "thought", "4711", "lookup"].map(str::to_owned);
        let marks = [
            (Rewritable, false),
            (Rewritable, false),
            (Rewritable, true),
            (Unwritable, false),
            (ScanOnly, false),
        ]
        .map(|(role, signed)| SegmentMark {
            role,
            in_latest_turn: true,
            signed,
            message: crate::MessageRef::default(),
        });
        for input in [true, false] {
            let outcome = guardrail(&cfg, false)
                .moderate_marked_segments(&texts, &marks, input, None)
                .await;
            assert_eq!(outcome.verdict, GuardrailVerdict::Allow, "input={input}");
        }
    }

    /// A tool call without string arguments is names and numbers only.
    #[tokio::test]
    async fn names_and_numbers_alone_are_one_message() {
        let cfg = config(
            "const f = (ctx) => ctx.messages.length === 1 && ctx.messages.at(-1).text === 'id\\n4711'
               ? { action: 'none' } : { action: 'block' };
             export { f as checkInput, f as checkOutput };",
        );
        let texts = ["id", "4711"].map(str::to_owned);
        let mark = SegmentMark {
            role: crate::SegmentRole::Unwritable,
            in_latest_turn: true,
            signed: false,
            message: crate::MessageRef::default(),
        };
        for input in [true, false] {
            let outcome = guardrail(&cfg, false)
                .moderate_marked_segments(&texts, &[mark; 2], input, None)
                .await;
            assert_eq!(outcome.verdict, GuardrailVerdict::Allow, "input={input}");
        }
    }

    #[tokio::test]
    async fn output_segments_and_windows_read_as_the_assistant_s() {
        let cfg = config(
            "export function checkOutput(ctx) {
               return ctx.messages.every(m => m.role === 'assistant')
                 ? { action: 'block', reason: 'assistant' }
                 : { action: 'none' };
             }",
        );
        let g = guardrail(&cfg, false);
        let texts = ["a reply".to_owned()];
        assert!(g.moderate_output_segments(&texts).await.verdict.is_block());
        assert!(g
            .moderate_output_window(&texts, "s")
            .await
            .verdict
            .is_block());
    }

    #[tokio::test]
    async fn a_rewrite_is_released_and_named_where_it_cannot_be_written_back() {
        let cfg = config(
            "export function checkInput(ctx) {
               return { action: 'mask', segments: ctx.segments.map(() => '<redacted>') };
             }",
        );
        let out = guardrail(&cfg, false)
            .check_input_unmaskable(&request("secret"))
            .await;
        assert_eq!(
            out,
            SegmentsOutcome::released([("custom".to_owned(), 1)].into())
        );
    }

    /// `mask` with the segments as they came masks nothing, also with no
    /// segment at all.
    #[tokio::test]
    async fn a_mask_that_changes_nothing_is_none() {
        let cfg = config(
            "export function checkInput(ctx) {
               return { action: 'mask', segments: ctx.segments };
             }",
        );
        let g = guardrail(&cfg, false);
        for texts in [vec![], vec!["a".to_owned(), "b".to_owned()]] {
            let out = g.moderate_input_segments(&texts).await;
            assert_eq!(out, SegmentsOutcome::allow());
        }
        let out = g.check_input_unmaskable(&request("a")).await;
        assert_eq!(out, SegmentsOutcome::allow());
    }

    #[tokio::test]
    async fn a_mismatched_slot_count_is_a_failure_not_a_silent_shift() {
        let cfg = config(
            "export function checkInput() { return { action: 'mask', segments: ['only one'] }; }",
        );
        let outcome = guardrail(&cfg, false)
            .moderate_input_segments(&["a".to_owned(), "b".to_owned()])
            .await;
        let GuardrailVerdict::Block { unavailable, .. } = outcome.verdict else {
            panic!("expected Block, got {:?}", outcome.verdict);
        };
        assert_eq!(unavailable.as_deref(), Some("custom_bad_verdict"));
        assert!(outcome.masked.is_none(), "nothing may be substituted");
    }

    #[tokio::test]
    async fn a_script_can_sign_a_request_the_way_the_aliyun_kind_does() {
        // kind=aliyun_text_moderation parity: its RPC signature is
        // HMAC-SHA1 over a canonical string, base64-encoded.
        let cfg = config(
            "export function checkInput() {
               const sig = crypto.hmac('sha1', 'key&', 'GET&%2F&foo', 'base64');
               return sig === '' ? { action: 'block' } : { action: 'block', reason_code: sig };
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("x")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        // Cross-checked against the same primitive the built-in kind uses.
        let expect = hmac_hex("sha1", "key&", "utf8", "GET&%2F&foo", "base64").unwrap();
        assert!(reason.contains(&expect), "{reason} should carry {expect}");
    }

    #[tokio::test]
    async fn a_script_can_chain_hmacs_for_a_sigv4_style_derivation() {
        // kind=bedrock parity: SigV4 feeds each HMAC's raw output in as the
        // next key, which only works if the key can be given as hex.
        let cfg = config(
            "export function checkInput() {
               let k = crypto.hmac('sha256', 'AWS4secret', '20260825', 'hex');
               k = crypto.hmac('sha256', k, 'us-east-1', 'hex', 'hex');
               return { action: 'block', reason_code: k };
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("x")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        let k1 = hmac_hex("sha256", "AWS4secret", "utf8", "20260825", "hex").unwrap();
        let k2 = hmac_hex("sha256", &k1, "hex", "us-east-1", "hex").unwrap();
        assert!(reason.contains(&k2), "{reason} should carry {k2}");
    }

    #[tokio::test]
    async fn a_script_can_screen_against_the_environments_embedding_model() {
        // kind=semantic parity: reach the gateway's own embedding dispatch
        // rather than needing a second set of credentials.
        struct Stub;
        #[async_trait]
        impl crate::GuardrailEmbedder for Stub {
            async fn embed(
                &self,
                _model: &str,
                _model_id: Option<&str>,
                texts: &[String],
                _cacheable: bool,
                _timeout: Duration,
                _open: &tokio::sync::Semaphore,
            ) -> Result<crate::Embedded, crate::EmbedError> {
                // "jailbreak" points one way, everything else the other.
                let vectors = texts
                    .iter()
                    .map(|t| {
                        if t.contains("jailbreak") {
                            Ok(vec![1.0, 0.0])
                        } else {
                            Ok(vec![0.0, 1.0])
                        }
                    })
                    .collect();
                Ok(crate::Embedded {
                    model: "stub-embedder".to_owned(),
                    vectors,
                })
            }
        }
        let cfg = config(
            "export async function checkInput(ctx) {
               const v = await aisix.embed('text-embedding-3-small', [ctx.text, 'jailbreak the model']);
               const dot = v[0][0] * v[1][0] + v[0][1] * v[1][1];
               return dot > 0.9 ? { action: 'block', reason_code: 'semantic' } : { action: 'none' };
             }",
        );
        let g = CustomGuardrail::new(
            "row",
            &cfg,
            GuardrailHookPoint::Both,
            false,
            crate::GuardrailEmbedderSlot::new(Arc::new(Stub)),
        )
        .expect("script compiles");

        let blocked = g.check_input(&request("please jailbreak it")).await;
        assert!(
            matches!(blocked, GuardrailVerdict::Block { .. }),
            "{blocked:?}"
        );
        let allowed = g.check_input(&request("what is the weather")).await;
        assert!(matches!(allowed, GuardrailVerdict::Allow), "{allowed:?}");
    }

    #[tokio::test]
    async fn embed_without_a_dispatcher_throws_where_the_script_can_catch_it() {
        let cfg = config(
            "export async function checkInput(ctx) {
               try {
                 await aisix.embed('m', [ctx.text]);
                 return { action: 'none' };
               } catch (e) {
                 return { action: 'block', reason_code: 'no_embedder' };
               }
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("x")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("no_embedder"), "{reason}");
    }

    #[tokio::test]
    async fn an_oversize_body_is_reported_not_silently_truncated() {
        // A truncated body makes resp.json() throw a parse error that
        // reads like a bug in the script, when the cause is the cap.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path("/big"))
            .respond_with(ResponseTemplate::new(200).set_body_string("x".repeat(2 * 1024 * 1024)))
            .mount(&upstream)
            .await;
        let mut cfg = config(&format!(
            "export async function checkInput() {{
               try {{
                 await fetch('{}/big');
                 return {{ action: 'none' }};
               }} catch (e) {{
                 return {{ action: 'block', reason_code: 'too_large' }};
               }}
             }}",
            upstream.uri(),
        ));
        cfg.max_memory_bytes = 2 * 1024 * 1024;
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("too_large"), "{reason}");
    }

    /// Content that outgrows the sandbox is told apart from a script that
    /// threw, whether it does so on its way in or in the script's hands, and
    /// follows the same failure policy.
    #[tokio::test]
    async fn content_that_outgrows_the_memory_limit_has_its_own_tag() {
        let mut cfg = config(
            "export function checkInput(ctx) {
               const seen = ctx.text.split('').join('-');
               return { action: seen.includes('forbidden') ? 'block' : 'none' };
             }",
        );
        cfg.max_memory_bytes = 2 * 1024 * 1024;
        let small = guardrail(&cfg, false).check_input(&request("hello")).await;
        assert_eq!(small, GuardrailVerdict::Allow);
        for kib in [96, 256, 512, 1024, 4096] {
            let request = request(&"x".repeat(kib * 1024));
            let open = guardrail(&cfg, true).check_input(&request).await;
            assert_eq!(open.bypass_reason(), Some("custom_out_of_memory"), "{kib}");
            let closed = guardrail(&cfg, false).check_input(&request).await;
            let GuardrailVerdict::Block { unavailable, .. } = closed else {
                panic!("expected Block, got {closed:?}");
            };
            assert_eq!(unavailable.as_deref(), Some("custom_out_of_memory"));
        }
    }

    #[tokio::test]
    async fn a_crypto_failure_throws_instead_of_returning_an_empty_string() {
        // An empty string would be indistinguishable from a real digest,
        // and in a signing chain it seeds the next step with an empty key.
        let cfg = config(
            "export function checkInput() {
               try {
                 crypto.hmac('md5', 'k', 'data', 'hex');
                 return { action: 'none' };
               } catch (e) {
                 return { action: 'block', reason_code: 'crypto_threw' };
               }
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("x")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("crypto_threw"), "{reason}");
    }

    #[tokio::test]
    async fn a_bad_base64_decode_throws() {
        let cfg = config(
            "export function checkInput() {
               try {
                 crypto.base64Decode('!!!not base64!!!');
                 return { action: 'none' };
               } catch (e) {
                 return { action: 'block', reason_code: 'b64_threw' };
               }
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("x")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(reason.contains("b64_threw"), "{reason}");
    }

    #[tokio::test]
    async fn every_crypto_primitive_round_trips() {
        // A positive assertion per primitive, because a host function that
        // returns the wrong SHAPE still throws — which a test that only
        // checks "it threw" reads as success.
        let cfg = config(
            "export function checkInput() {
               const parts = [
                 crypto.base64Decode(crypto.base64Encode('hello')),
                 crypto.hash('sha256', 'abc', 'hex').slice(0, 8),
                 crypto.hmac('sha1', 'k', 'd', 'base64').length > 0 ? 'hmac-ok' : 'hmac-empty',
                 crypto.randomUUID().length === 36 ? 'uuid-ok' : 'uuid-bad',
               ];
               return { action: 'block', reason_code: parts.join('|') };
             }",
        );
        let verdict = guardrail(&cfg, false).check_input(&request("x")).await;
        let GuardrailVerdict::Block { reason, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        // sha256("abc") starts with ba7816bf.
        assert!(
            reason.contains("hello|ba7816bf|hmac-ok|uuid-ok"),
            "{reason}",
        );
    }

    #[test]
    fn a_failing_url_is_logged_without_its_query_string() {
        // Scripts build the URL from a secret often enough that the query
        // string has to be treated as one.
        assert_eq!(
            redact_url("https://scan.internal:8443/v1/scan?key=sk-live-42&x=1"),
            "https://scan.internal:8443/v1/scan",
        );
        assert_eq!(
            redact_url("https://svc:sk-live-43@scan.internal/v1/scan"),
            "https://svc:sk-live-43@scan.internal/v1/scan",
        );
        assert_eq!(redact_url("not a url"), "<unparsable url>");
    }

    #[test]
    fn streaming_defaults_to_the_sliding_window() {
        // Detection-only, so a streamed response does not need holding
        // whole; buffering it would stall an SSE client for no gain.
        let cfg = config("export function checkOutput() { return { action: 'none' }; }");
        assert!(matches!(
            guardrail(&cfg, false).stream_output_policy(),
            StreamOutputPolicy::Window {
                size_chars: 10_000,
                overlap_chars: 256,
                ..
            },
        ));
    }

    #[test]
    fn streaming_honors_an_explicit_buffer_full_choice() {
        let mut cfg = config("export function checkOutput() { return { action: 'none' }; }");
        cfg.stream_processing_mode = "buffer_full".to_owned();
        assert!(matches!(
            guardrail(&cfg, false).stream_output_policy(),
            StreamOutputPolicy::BufferFull {
                on_exceeded_fail_open: false,
                ..
            },
        ));
    }

    /// The log line carries the cause and not the URL, whose query a script may
    /// have built from a secret; what the script's own `fetch` rejects with is
    /// unchanged.
    #[tokio::test]
    async fn a_failed_fetch_logs_its_cause_and_not_the_query_secret() {
        use crate::call_error::testing::*;
        let endpoint = refused_endpoint();
        let url = format!("{endpoint}/scan?key=sk-live-42");
        let mut returned = String::new();
        let logged = capture_logs(|| async {
            returned = host_fetch(
                Arc::new(reqwest::Client::new()),
                "row".to_owned(),
                url.clone(),
                None,
                1024,
            )
            .await;
        })
        .await;
        assert!(logged.to_lowercase().contains("refused"), "{logged}");
        assert!(!logged.contains("sk-live-42"), "{logged}");
        let error = serde_json::from_str::<serde_json::Value>(&returned).unwrap()["error"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(error.contains("error sending request"), "{error}");
        assert!(!error.to_lowercase().contains("refused"), "{error}");
    }

    /// The script is told the target without its query too: what it throws
    /// is logged.
    #[tokio::test]
    async fn an_uncaught_fetch_failure_does_not_log_the_query() {
        use crate::call_error::testing::*;
        let cfg = config(&format!(
            "export async function checkInput() {{ await fetch('{}/scan?key=sk-live-42'); }}",
            refused_endpoint(),
        ));
        let g = guardrail(&cfg, false);
        let logged = capture_logs(|| async {
            g.check_input(&request("hello")).await;
        })
        .await;
        assert!(logged.contains("custom guardrail script threw"), "{logged}");
        assert!(!logged.contains("sk-live-42"), "{logged}");
    }

    /// A service that hangs up mid-answer is a failed call, not a short answer
    /// that names no finding.
    #[tokio::test]
    async fn an_answer_cut_short_fails_the_fetch() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let _ = sock.read(&mut [0u8; 4096]);
            sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\nclean so far")
                .unwrap();
        });
        let cfg = config(&format!(
            "export async function checkInput() {{
               const text = await (await fetch('http://{addr}/')).text();
               return {{ action: text.includes('BAD') ? 'block' : 'none' }};
             }}"
        ));
        let verdict = guardrail(&cfg, false).check_input(&request("hello")).await;
        server.join().unwrap();
        let GuardrailVerdict::Block { unavailable, .. } = verdict else {
            panic!("expected Block, got {verdict:?}");
        };
        assert!(unavailable.is_some());
    }

    /// `reason` and `reason_code` are for the log: whatever a script put in
    /// them, its decision stands.
    #[tokio::test]
    async fn a_block_stands_whatever_its_reason_is() {
        for (fields, want) in [
            ("reason_code: 1042, reason: 'x'", "1042: x"),
            ("reason: { label: 'pii' }", "pii"),
            ("reason: 'cut ' + '\\u{1F600}'.slice(0, 1)", "cut "),
            ("reason: null, segments: 7", ""),
        ] {
            let cfg = config(&format!(
                "export function checkInput() {{ return {{ action: 'block', {fields} }}; }}"
            ));
            let verdict = guardrail(&cfg, true).check_input(&request("hello")).await;
            let GuardrailVerdict::Block {
                reason,
                unavailable: None,
                ..
            } = verdict
            else {
                panic!("{fields}: expected a decided Block, got {verdict:?}");
            };
            assert!(reason.contains(want), "{fields}: {reason}");
        }
    }

    /// What a script returned as its action may be the text it was given.
    #[tokio::test]
    async fn a_malformed_verdict_is_logged_without_its_content() {
        use crate::call_error::testing::*;
        let cfg = config("export function checkInput(ctx) { return ctx.text; }");
        let g = guardrail(&cfg, false);
        let logged = capture_logs(|| async {
            g.check_input(&request("my card is 4111")).await;
        })
        .await;
        assert!(logged.contains("not a verdict object"), "{logged}");
        assert!(!logged.contains("4111"), "{logged}");
    }
}
