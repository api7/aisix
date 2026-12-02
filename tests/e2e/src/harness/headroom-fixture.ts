import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer, type IncomingHttpHeaders, type ServerResponse } from "node:http";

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
export const TOKENS = { before: 1900, after: 120, saved: 1780 };

export const SURFACES = [
  { wire: "chat", path: "/v1/chat/completions", entry: "headroom-chat", model: "gpt-4o-mini" },
  { wire: "messages", path: "/v1/messages", entry: "headroom-messages", model: "claude-sonnet-4-6" },
  { wire: "responses", path: "/v1/responses", entry: "headroom-responses", model: "gpt-4o" },
] as const;

export type Surface = (typeof SURFACES)[number];
type Wire = Surface["wire"];
type JsonObject = Record<string, unknown>;
type Exchange = [JsonObject, JsonObject];

const LOGS = Array.from({ length: 180 }, (_, i) =>
  i === 113 ? `record ${i} WARN ${DIAGNOSTIC}` : `record ${i} INFO fixture gateway request completed normally`,
).join("\n");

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

function exchange(wire: Wire, name: string, result: string): Exchange {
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
      return { ...base, instructions: SYSTEM, input };
    }
  }
}

export function usage(wire: Wire, input: number, output: number): JsonObject {
  if (wire === "messages") return { input_tokens: input, output_tokens: output };
  const total_tokens = input + output;
  if (wire === "responses") return { input_tokens: input, output_tokens: output, total_tokens };
  return { prompt_tokens: input, completion_tokens: output, total_tokens };
}

function modelReply(wire: Wire, model: unknown, retrieve: boolean): JsonObject {
  const call = toolCall(wire, RETRIEVE);
  const common = { model, usage: retrieve ? usage(wire, 17, 3) : usage(wire, 37, 7) };
  switch (wire) {
    case "chat": {
      const message = retrieve
        ? { role: "assistant", content: null, tool_calls: [call] }
        : { role: "assistant", content: FINAL };
      return {
        ...common, id: "chatcmpl-headroom", object: "chat.completion", created: 1_700_000_000,
        choices: [{ index: 0, message, finish_reason: retrieve ? "tool_calls" : "stop" }],
      };
    }
    case "messages":
      return {
        ...common, id: "msg_headroom", type: "message", role: "assistant",
        content: retrieve ? [call] : [{ type: "text", text: FINAL }],
        stop_reason: retrieve ? "tool_use" : "end_turn", stop_sequence: null,
      };
    case "responses":
      return {
        ...common, id: "resp_headroom", object: "response", status: "completed",
        output: retrieve ? [{ ...call, id: "fc_headroom", status: "completed" }] : [{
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
  await once(server.listen(0, "127.0.0.1"), "listening");
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("fixture has no TCP address");
  return {
    baseUrl: `http://127.0.0.1:${address.port}`,
    calls,
    close: () => new Promise<void>((resolve, reject) => server.close((err) => err ? reject(err) : resolve())),
  };
}

// Service shapes from the Headroom v0.45.0 gateway turn protocol.
// https://github.com/headroomlabs-ai/headroom/blob/v0.45.0/docs/content/docs/proxy.mdx#L703-L785
export function startHeadroomFixture() {
  const turns = new Map<string, { wire: Wire; request: JsonObject }>();
  return startFixture(({ path, method, headers, body }, res) => {
    if (headers.authorization !== `Bearer ${HEADROOM_TOKEN}`) return json(res, 401, { error: "no auth" });
    if (method !== "POST") return json(res, 405, { error: "POST required" });

    if (path === "/v1/compress") {
      if (body.model === UNAVAILABLE) return json(res, 503, { error: "Headroom unavailable" });
      if (body.model === INVALID) return json(res, 200, { body: "not a provider request" });

      const { config, gateway, ...request } = body;
      const wire = Array.isArray(request.input) ? "responses" : "system" in request ? "messages" : "chat";
      const historyKey = wire === "responses" ? "input" : "messages";
      const turnId = randomUUID().replaceAll("-", "");
      const ccr = (config as JsonObject | undefined)?.mode === "ccr"
        && (gateway as JsonObject | undefined)?.can_redrive === true;
      const summary = ccr ? `${SUMMARY} [180 lines compressed; hash=${HASH}]` : SUMMARY;
      const history = JSON.parse(JSON.stringify(request[historyKey])
        .replace(JSON.stringify(LOGS), JSON.stringify(summary))
        .replace(SYSTEM, "rewritten system prompt")
        .replace(ASSISTANT_HISTORY, "rewritten assistant history")
        .replace(MASKED_PROMPT, "rewritten current user prompt")
        .replace(PREFIX, "rewritten old user prompt")) as JsonObject[];
      const compressed = { ...request, [historyKey]: history };
      if (ccr) {
        const tools = [...(Array.isArray(request.tools) ? request.tools : []), tool(wire, RETRIEVE)];
        compressed.tools = tools;
        turns.set(turnId, {
          wire,
          request: { ...compressed, [historyKey]: [...history, ...exchange(wire, RETRIEVE, LOGS)] },
        });
      }
      return json(res, 200, {
        body: compressed, wire_shape: wire === "responses" ? "openai_responses" : "messages",
        turn_id: turnId, obligations: ccr ? ["redrive", "relay_usage"] : [],
        tokens_before: TOKENS.before, tokens_after: TOKENS.after, tokens_saved: TOKENS.saved,
        ccr_hashes: ccr ? [HASH] : [],
      });
    }

    if (path === "/v1/compress/response" && typeof body.turn_id === "string") {
      const turn = turns.get(body.turn_id);
      if (!turn) return json(res, 404, { error: "unknown turn" });
      const reply = JSON.stringify(body.response ?? null);
      if (body.round === 0 && reply.includes(RETRIEVE) && reply.includes(HASH)) {
        return json(res, 200, { action: "redrive", turn_id: body.turn_id, round: 1, request: turn.request });
      }
      if (body.round === 1) {
        turns.delete(body.turn_id);
        return json(res, 200, {
          action: "done", turn_id: body.turn_id, rounds: 1,
          response: { ...(body.response as JsonObject), usage: usage(turn.wire, 54, 10) },
          billed_usage: { input_tokens: 54, output_tokens: 10 }, frozen_message_count: null, usage_applied: false,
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
        res.end(choice({ content: STREAM_LAST }) + choice({}, "stop")
          + frame({ choices: [], usage: STREAM_USAGE }) + "data: [DONE]\n\n");
      }
      return;
    }

    const hasRetrieveTool = JSON.stringify(body.tools ?? []).includes(RETRIEVE);
    const hasRetrieveResult = JSON.stringify(body[surface.wire === "responses" ? "input" : "messages"] ?? [])
      .includes(surface.wire === "messages" ? `toolu_${RETRIEVE}` : `call_${RETRIEVE}`);
    return json(res, 200, modelReply(surface.wire, body.model, hasRetrieveTool && !hasRetrieveResult));
  });
}
