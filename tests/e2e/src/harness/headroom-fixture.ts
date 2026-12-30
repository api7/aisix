import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer, type IncomingHttpHeaders, type ServerResponse } from "node:http";
import { setTimeout as delay } from "node:timers/promises";

export const HEADROOM_TOKEN = "headroom-e2e-token";
export const MODEL_TOKEN = "headroom-e2e-provider";
export const RETRIEVE = "headroom_retrieve";
export const HASH = "d124ed96c0a9";
export const SUMMARY = "Archived log compaction summary";
export const DIAGNOSTIC = "synthetic unusual record";
export const EMAIL = "archivist@example.com";
export const MASKED_PROMPT = "Check the unusual record and report to [EMAIL_REDACTED].";
export const ASSISTANT_HISTORY = "The logs were archived.";
export const SYSTEM = "Answer from the tool results.";
export const PREFIX = "Review the archived service logs.";
export const REASONING = "opaque-reasoning-placeholder";
export const FINAL = "The original log confirms the unusual record.";
export const STREAM_FIRST = "The log was checked. ";
export const STREAM_LAST = "No further action.";
export const STREAM_USAGE = { prompt_tokens: 11, completion_tokens: 4, total_tokens: 15 };
export const UNAVAILABLE = "fixture-model-unavailable";
export const INVALID = "fixture-model-invalid";
export const NO_MARKERS = "fixture-model-no-markers";
export const PARTIAL_USAGE = "fixture-model-partial-usage";
export const MISSING_USAGE = "fixture-model-missing-usage";
export const FINAL_MISSING_USAGE = "fixture-model-final-missing-usage";
export const EXPIRED_TURN = "fixture-model-expired-turn";
export const CLAUDE_ON_CHAT = "claude-on-chat-completions";
export const CLIENT_HASH = "ABCDEF012345";
export const CLIENT_MARKER = `Compacted by the client <<ccr:${CLIENT_HASH}>>`;
export const FAILED_RELAY = "fixture-model-failed-relay";
export const SLOW_RELAY = "fixture-model-slow-relay";
export const SLOW_PROVIDER = "fixture-model-slow-provider";
export const SLOW_PROVIDER_BODY = "fixture-model-slow-provider-body";
export const DUPLICATE_CALL = "fixture-duplicate-call";
export const DUPLICATE_RESULT = "fixture-duplicate-result";
export const RATE_LIMITED = "fixture-provider-throttled";
export const TRUNCATED_BODY = "fixture-provider-truncated";
export const TRUNCATED_TOOL = "fixture-provider-truncated-tool";
export const TRUNCATED_TEXT = "visible provider prefix";
export const LARGE_BODY = "fixture-provider-oversized";
export const MIXED_TOOLS = "fixture-mixed-tool-calls";
export const RESPONSES_BRIDGED_MODEL = "fixture-bridged-responses";
export const DEFERRED_APPLICATION_CALL = "call_app_before_retrieval";
export const FINAL_APPLICATION_CALL = "call_app_after_retrieval";
export const TOKENS = { before: 1900, after: 120, saved: 1780 };
export const RESPONSES_REASONING = {
  type: "reasoning", id: "rs_fixture", encrypted_content: "provider-opaque-state", summary: [],
};

export const SURFACES = [
  { wire: "chat", path: "/v1/chat/completions", entry: "headroom-chat", model: "gpt-4o-mini" },
  { wire: "messages", path: "/v1/messages", entry: "headroom-messages", model: "claude-sonnet-4-6" },
  { wire: "responses", path: "/v1/responses", entry: "headroom-responses", model: "gpt-4o" },
] as const;

export type Surface = (typeof SURFACES)[number];
type Wire = Surface["wire"];
type JsonObject = Record<string, unknown>;
type Exchange = [JsonObject, JsonObject];

export const LOGS = Array.from({ length: 180 }, (_, i) =>
  i === 113 ? `record ${i} WARN ${DIAGNOSTIC}` : `record ${i} INFO fixture gateway request completed normally`,
).join("\n");
export const RETRIEVED_EXCERPT = LOGS.split("\n").slice(112, 115).join("\n");

const READ_LOGS = "read_logs";

function tool(wire: Wire, name: string): JsonObject {
  const schema = name === RETRIEVE
    ? { type: "object", properties: { hash: { type: "string" } }, required: ["hash"] }
    : { type: "object", properties: {} };
  if (wire === "messages") return { name, input_schema: schema };
  if (wire === "responses") return { type: "function", name, parameters: schema };
  return { type: "function", function: { name, parameters: schema } };
}

function toolCall(wire: Wire, name: string): JsonObject {
  const args = name === RETRIEVE ? { hash: HASH } : {};
  switch (wire) {
    case "chat":
      return { id: `call_${name}`, type: "function", function: { name, arguments: JSON.stringify(args) } };
    case "messages":
      return { type: "tool_use", id: `toolu_${name}`, name, input: args };
    case "responses":
      return { type: "function_call", call_id: `call_${name}`, name, arguments: JSON.stringify(args) };
  }
}

export function exchange(wire: Wire, name: string, result: string): Exchange {
  const call = toolCall(wire, name);
  switch (wire) {
    case "chat":
      return [
        { role: "assistant", content: null, tool_calls: [call] },
        { role: "tool", tool_call_id: call.id, content: result },
      ];
    case "messages":
      return [
        { role: "assistant", content: [call] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: call.id, content: result }] },
      ];
    case "responses":
      return [call, { type: "function_call_output", call_id: call.call_id, output: result }];
  }
}

export function generationRequest(surface: Surface, entry: string, stream: boolean): JsonObject {
  const { wire } = surface;
  const prefix = wire === "messages"
    ? [{ type: "text", text: PREFIX, cache_control: { type: "ephemeral" } }]
    : PREFIX;
  const history = [
    { role: "user", content: prefix },
    ...exchange(wire, READ_LOGS, LOGS),
    { role: "assistant", content: ASSISTANT_HISTORY },
    { role: "user", content: MASKED_PROMPT.replace("[EMAIL_REDACTED]", EMAIL) },
  ];
  const base = { model: entry, stream, tools: [tool(wire, READ_LOGS)] };
  switch (wire) {
    case "chat":
      return {
        ...base,
        messages: [{ role: "system", content: SYSTEM }, ...history],
        ...(stream ? { stream_options: { include_usage: true } } : {}),
      };
    case "messages":
      return { ...base, system: SYSTEM, max_tokens: 320, messages: history };
    case "responses": {
      const input = [...history];
      input.splice(-1, 0, { type: "reasoning", encrypted_content: REASONING, summary: [] });
      return { ...base, instructions: SYSTEM, input, parallel_tool_calls: false };
    }
  }
}

export function usage(wire: Wire, input: number, output: number, total_tokens = input + output): JsonObject {
  if (wire === "messages") return { input_tokens: input, output_tokens: output };
  if (wire === "responses") return { input_tokens: input, output_tokens: output, total_tokens };
  return { prompt_tokens: input, completion_tokens: output, total_tokens };
}

function modelReply(wire: Wire, body: JsonObject, retrieve: boolean): JsonObject {
  const call = toolCall(wire, RETRIEVE);
  const { model } = body;
  let reported = retrieve ? usage(wire, 17, 3) : usage(wire, 37, 7);
  if (wire === "messages") {
    Object.assign(reported, {
      cache_creation_input_tokens: retrieve ? 12 : 0,
      cache_creation: {
        ephemeral_5m_input_tokens: retrieve ? 5 : 0,
        ephemeral_1h_input_tokens: retrieve ? 7 : 0,
      },
      cache_read_input_tokens: retrieve ? 0 : 8,
    });
  }
  if (wire === "responses" && JSON.stringify(body.tools ?? []).includes(RETRIEVE)) {
    reported.total_tokens = retrieve ? 24 : 50;
    reported.input_tokens_details = {
      ...(retrieve ? { audio_tokens: 3, image_tokens: 0 } : { audio_tokens: 5 }),
      cache_write_tokens: retrieve ? 12 : 8,
      cache_write_tokens_details: { ttl_30m_tokens: retrieve ? 12 : 8, ttl_12h_tokens: 0 },
    };
    reported.output_tokens_details = retrieve ? { audio_tokens: 0 } : { image_tokens: 2 };
  }
  if (wire === "chat" && model === RESPONSES_BRIDGED_MODEL) {
    reported.prompt_tokens_details = {
      cache_write_tokens: retrieve ? 6 : 7,
      cache_write_tokens_details: { ttl_12h_tokens: retrieve ? 6 : 7 },
    };
  }
  if (retrieve && model === PARTIAL_USAGE) reported = { completion_tokens: 0 };
  if (!retrieve && model === FINAL_MISSING_USAGE) {
    reported = wire === "chat" ? { completion_tokens: 0 } : { output_tokens: 0 };
  }
  const missing = retrieve && (model === MISSING_USAGE || model === FAILED_RELAY);
  const common = { model, usage: missing ? undefined : reported };
  const calls = retrieve ? [call] : [];
  if (model === MIXED_TOOLS) {
    calls.push({
      ...toolCall(wire, READ_LOGS),
      id: retrieve ? DEFERRED_APPLICATION_CALL : FINAL_APPLICATION_CALL,
    });
  }
  switch (wire) {
    case "chat": {
      const message = calls.length
        ? { role: "assistant", content: null, tool_calls: calls }
        : { role: "assistant", content: FINAL };
      return {
        ...common, id: "chatcmpl-headroom", object: "chat.completion", created: 1_700_000_000,
        choices: [{ index: 0, message, finish_reason: calls.length ? "tool_calls" : "stop" }],
      };
    }
    case "messages":
      return {
        ...common, id: "msg_headroom", type: "message", role: "assistant",
        content: calls.length ? calls : [{ type: "text", text: FINAL }],
        stop_reason: calls.length ? "tool_use" : "end_turn", stop_sequence: null,
      };
    case "responses":
      return {
        ...common, id: "resp_headroom", object: "response", status: "completed",
        tools: body.tools, parallel_tool_calls: body.parallel_tool_calls,
        output: retrieve ? [RESPONSES_REASONING, { ...call, id: "fc_headroom", status: "completed" }] : [{
          id: "msg_headroom", type: "message", role: "assistant", status: "completed",
          content: [{ type: "output_text", text: FINAL }],
        }],
      };
  }
}

interface Call {
  path: string;
  method?: string;
  headers: IncomingHttpHeaders;
  body: JsonObject;
}

function json(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(body));
}

async function startFixture(handle: (call: Call, res: ServerResponse) => void | Promise<void>) {
  const calls: Call[] = [];
  const server = createServer(async (req, res) => {
    try {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk as Buffer);
      const call = {
        path: req.url ?? "/", method: req.method, headers: req.headers,
        body: JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}") as JsonObject,
      };
      calls.push(call);
      await handle(call, res);
    } catch {
      if (res.headersSent) res.destroy();
      else json(res, 400, { error: "invalid fixture request" });
    }
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await once(server.listen(0, "127.0.0.1"), "listening");
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("fixture has no TCP address");
  return {
    baseUrl: `http://127.0.0.1:${address.port}`,
    calls,
    close: () => new Promise<void>((resolve, reject) => {
      server.close((err) => err ? reject(err) : resolve());
      server.closeAllConnections();
    }),
  };
}

// Headroom reads the protocol off the body, and off the model name when the
// body fits both.
function wireOf(request: JsonObject): Wire {
  if (Array.isArray(request.input)) return "responses";
  if ("system" in request) return "messages";
  const rows = request.messages as JsonObject[];
  const isChat = JSON.stringify(request.tools ?? []).includes('"function"')
    || rows.some((row) => row.role === "tool" || row.role === "system" || row.tool_calls);
  return !isChat && String(request.model).includes("claude") ? "messages" : "chat";
}

// Headroom writes a compressed Messages tool result back as one text block.
function joinToolResults(rows: JsonObject[]): JsonObject[] {
  type Part = { type?: string; text?: string; content?: Part[] };
  return rows.map((row) => !Array.isArray(row.content) ? row : {
    ...row, content: (row.content as Part[]).map((part) => {
      const text = part.type === "tool_result" && Array.isArray(part.content)
        ? part.content.map((block) => block.text).join("\n") : undefined;
      return text === LOGS ? { ...part, content: [{ type: "text", text }] } : part;
    }),
  });
}

// Service shapes from the Headroom v0.45.0 gateway turn protocol.
// https://github.com/headroomlabs-ai/headroom/blob/v0.45.0/docs/content/docs/proxy.mdx#L703-L785
export function startHeadroomFixture() {
  const turns = new Map<string, { wire: Wire; request: JsonObject; firstUsage?: JsonObject }>();
  return startFixture(async ({ path, method, headers, body }, res) => {
    if (headers.authorization !== `Bearer ${HEADROOM_TOKEN}`) return json(res, 401, { error: "no auth" });
    if (method !== "POST") return json(res, 405, { error: "POST required" });

    if (path === "/v1/compress") {
      if (body.model === UNAVAILABLE) return json(res, 503, { error: "Headroom unavailable" });
      if (body.model === INVALID) return json(res, 200, { body: "not a provider request" });

      const { config, gateway, ...request } = body;
      const wire = wireOf(request);
      const historyKey = wire === "responses" ? "input" : "messages";
      const turnId = randomUUID().replaceAll("-", "");
      // Like the real service, compress every copy of the log it is sent and
      // report savings and retrieval markers only when it compressed one.
      const sent = JSON.stringify(joinToolResults(request[historyKey] as JsonObject[]));
      const compressible = sent.includes(JSON.stringify(LOGS));
      const ccr = compressible
        && (config as JsonObject | undefined)?.mode === "ccr"
        && (gateway as JsonObject | undefined)?.can_redrive === true
        && body.model !== NO_MARKERS;
      const summary = ccr ? `${SUMMARY} [180 lines compressed; hash=${HASH}]` : SUMMARY;
      const history = JSON.parse(sent
        .replaceAll(JSON.stringify(LOGS), JSON.stringify(summary))
        .replace(SYSTEM, "rewritten system prompt")
        .replace(ASSISTANT_HISTORY, "rewritten assistant history")
        .replace(MASKED_PROMPT, "rewritten current user prompt")
        .replace(PREFIX, "rewritten old user prompt")) as JsonObject[];
      const compressed = { ...request, [historyKey]: history };
      if (ccr) {
        const tools = [...(Array.isArray(request.tools) ? request.tools : []), tool(wire, RETRIEVE)];
        compressed.tools = tools;
        const original = JSON.stringify({
          hash: HASH, original_content: body.model === FINAL_MISSING_USAGE ? RETRIEVED_EXCERPT : LOGS,
        });
        const [assistant, result] = exchange(wire, RETRIEVE, original);
        const continuation = [assistant, result];
        if (body.model === DUPLICATE_CALL) continuation.unshift(assistant);
        if (body.model === DUPLICATE_RESULT) continuation.push(result);
        turns.set(turnId, {
          wire,
          request: { ...compressed, [historyKey]: [...history, ...continuation] },
        });
      }
      return json(res, 200, {
        body: compressed,
        wire_shape: wire === "responses" ? "openai_responses" : sent.includes('"toolUse"') ? "converse" : "messages",
        turn_id: turnId, obligations: ccr ? ["redrive"] : [],
        ...(compressible
          ? { tokens_before: TOKENS.before, tokens_after: TOKENS.after, tokens_saved: TOKENS.saved }
          : { tokens_before: 40, tokens_after: 40, tokens_saved: 0 }),
        // Markers the caller's own history holds are listed too.
        ccr_hashes: [...(ccr ? [HASH] : []), ...(sent.includes(CLIENT_HASH) ? [CLIENT_HASH.toLowerCase()] : [])],
      });
    }

    if (path === "/v1/compress/response" && typeof body.turn_id === "string") {
      const turn = turns.get(body.turn_id);
      if (!turn) return json(res, 404, { error: "unknown turn" });
      if (turn.request.model === EXPIRED_TURN) return json(res, 404, { error: "unknown turn" });
      if (turn.request.model === FAILED_RELAY) {
        turns.delete(body.turn_id);
        return json(res, 503, { error: "Headroom relay unavailable" });
      }
      const reply = JSON.stringify(body.response ?? null);
      if (body.round === 0 && reply.includes(RETRIEVE) && reply.includes(HASH)) {
        if (turn.request.model === SLOW_RELAY) await delay(750);
        turn.firstUsage = (body.usage as JsonObject | null) ?? {};
        return json(res, 200, { action: "redrive", turn_id: body.turn_id, round: 1, request: turn.request });
      }
      if (body.round === 1) {
        turns.delete(body.turn_id);
        const last = (body.usage as JsonObject | null) ?? {};
        const sum = (key: string) => Number(turn.firstUsage?.[key] ?? 0) + Number(last[key] ?? 0);
        const input = "input_tokens" in last || "output_tokens" in last ? sum("input_tokens") : sum("prompt_tokens");
        const output = "output_tokens" in last ? sum("output_tokens") : sum("completion_tokens");
        const cache = turn.wire === "messages" ? {
          cache_creation_input_tokens: sum("cache_creation_input_tokens"),
          cache_read_input_tokens: sum("cache_read_input_tokens"),
        } : {};
        return json(res, 200, {
          action: "done", turn_id: body.turn_id, rounds: 1,
          response: { ...(body.response as JsonObject), usage: { ...last, ...usage(turn.wire, input, output), ...cache } },
          billed_usage: { input_tokens: input, output_tokens: output, ...cache },
          frozen_message_count: null, usage_applied: false,
        });
      }
    }
    return json(res, 400, { error: "unexpected gateway turn" });
  });
}

export function startHeadroomModelFixture(streamTail: Promise<void>) {
  return startFixture(async ({ path, body }, res) => {
    const surface = SURFACES.find((s) => s.path === path);
    if (!surface) return json(res, 404, { error: "unknown model endpoint" });

    if (body.model === RATE_LIMITED) {
      return json(res, 429, { error: { message: "fixture provider throttled", type: "rate_limit_error" } });
    }
    if (body.model === TRUNCATED_BODY || body.model === TRUNCATED_TOOL || body.model === SLOW_PROVIDER_BODY) {
      res.writeHead(200, {
        "content-type": "application/json", "content-length": "512", "x-request-id": String(body.model),
      });
      res.write(body.model === TRUNCATED_TOOL
        ? `{"choices":[{"message":{"tool_calls":[{"function":{"arguments":"${HASH}`
        : `{"choices":[{"message":{"content":"${TRUNCATED_TEXT}`);
      // Leave this response open until the gateway enforces its deadline.
      if (body.model === SLOW_PROVIDER_BODY) return;
      await delay(40);
      res.destroy();
      return;
    }
    if (body.model === LARGE_BODY) {
      res.writeHead(200, { "content-type": "application/json", "x-request-id": LARGE_BODY });
      res.end(Buffer.alloc(33 * 1024 * 1024, " "));
      return;
    }

    if (body.stream === true && surface.wire === "chat") {
      const frame = (chunk: JsonObject) => `data: ${JSON.stringify({
        id: "chatcmpl-headroom-stream", object: "chat.completion.chunk", created: 1_700_000_000, model: body.model,
        ...chunk,
      })}\n\n`;
      const choice = (delta: JsonObject, finish_reason: string | null = null) => frame({
        choices: [{ index: 0, delta, finish_reason }],
      });
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(choice({ role: "assistant", content: STREAM_FIRST }));
      await streamTail;
      if (!res.destroyed) {
        const reported = body.model === FINAL_MISSING_USAGE ? { completion_tokens: 0 } : STREAM_USAGE;
        res.end(choice({ content: STREAM_LAST }) + choice({}, "stop")
          + frame({ choices: [], usage: reported }) + "data: [DONE]\n\n");
      }
      return;
    }

    const hasRetrieveTool = JSON.stringify(body.tools ?? []).includes(RETRIEVE);
    const hasRetrieveResult = JSON.stringify(body[surface.wire === "responses" ? "input" : "messages"] ?? [])
      .includes(surface.wire === "messages" ? `toolu_${RETRIEVE}` : `call_${RETRIEVE}`);
    if (body.model === SLOW_PROVIDER && hasRetrieveResult) await delay(750);
    return json(res, 200, modelReply(surface.wire, body, 
      hasRetrieveTool && !hasRetrieveResult && body.model !== EXPIRED_TURN));
  });
}
