import type { OpenAiUpstreamOptions } from "./upstream-openai.js";

/**
 * The endpoints that send one request to one upstream model, each with an
 * upstream answer it accepts and a call that gets it, for a spec whose
 * contract holds on all of them.
 */
export interface Surface {
  label: string;
  /** What `startOpenAiUpstream` takes for a request that succeeds. */
  ok: OpenAiUpstreamOptions;
  /** What the model on that upstream needs besides an OpenAI provider key. */
  model: {
    key?: Record<string, unknown>;
    row?: Record<string, unknown>;
    /** `api_base` is the upstream's root, without `/v1`. */
    root?: boolean;
  };
  call: (proxyUrl: string, auth: Record<string, string>, model: string) => Promise<Response>;
}

const ANTHROPIC = {
  root: true,
  key: { provider: "anthropic", adapter: "anthropic" },
  row: { provider: "anthropic", model_name: "claude-3-5-haiku-20241022" },
};
// Without a Responses API of its own, so the gateway calls Chat Completions.
const BRIDGED = { key: { apis: {} } };

const CHAT_BODY = {
  id: "chatcmpl-1136",
  object: "chat.completion",
  created: 1,
  model: "upstream-echo",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};
const CHAT_STREAM = [
  JSON.stringify({
    id: "chatcmpl-1136",
    object: "chat.completion.chunk",
    model: "upstream-echo",
    choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-1136",
    object: "chat.completion.chunk",
    model: "upstream-echo",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  }),
  "[DONE]",
];
const ANTHROPIC_BODY = {
  id: "msg_1136",
  type: "message",
  role: "assistant",
  model: "claude-3-5-haiku-20241022",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 3, output_tokens: 2 },
};
// One body every single-shot endpoint's response parser accepts.
const SINGLE_SHOT_BODY = {
  id: "video_1136",
  object: "video",
  status: "queued",
  progress: 0,
  created: 1,
  created_at: 1,
  model: "upstream-echo",
  text: "ok",
  choices: [{ index: 0, text: "ok", finish_reason: "stop" }],
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2], url: "https://example.com/i.png" }],
  results: [{ index: 0, relevance_score: 0.9 }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5, input_tokens: 3, output_tokens: 2 },
};

const json =
  (path: string, body: (model: string) => Record<string, unknown>) =>
  (proxyUrl: string, auth: Record<string, string>, model: string): Promise<Response> =>
    fetch(`${proxyUrl}${path}`, {
      method: "POST",
      headers: { ...auth, "content-type": "application/json" },
      body: JSON.stringify(body(model)),
    });
const multipart =
  (path: string, file: string, fields: Record<string, string> = {}) =>
  (proxyUrl: string, auth: Record<string, string>, model: string): Promise<Response> => {
    const form = new FormData();
    form.set("model", model);
    for (const [k, v] of Object.entries(fields)) form.set(k, v);
    form.set(file, new Blob([new Uint8Array([0x49, 0x44, 0x33])], { type: "application/octet-stream" }), "f.bin");
    return fetch(`${proxyUrl}${path}`, { method: "POST", headers: auth, body: form });
  };

const chat = (stream: boolean) =>
  json("/v1/chat/completions", (model) => ({ model, stream, messages: [{ role: "user", content: "hi" }] }));
const messages = (stream: boolean) =>
  json("/v1/messages", (model) => ({
    model,
    stream,
    max_tokens: 16,
    messages: [{ role: "user", content: "hi" }],
  }));
const responses = (stream: boolean) => json("/v1/responses", (model) => ({ model, stream, input: "hi" }));

export const surfaces: Surface[] = [
  { label: "chat", model: {}, ok: { nonStreamBody: CHAT_BODY }, call: chat(false) },
  { label: "chat-stream", model: {}, ok: { streamEvents: CHAT_STREAM }, call: chat(true) },
  { label: "messages-bridged", model: {}, ok: { nonStreamBody: CHAT_BODY }, call: messages(false) },
  { label: "messages-bridged-stream", model: {}, ok: { streamEvents: CHAT_STREAM }, call: messages(true) },
  { label: "messages-native", model: ANTHROPIC, ok: { nonStreamBody: ANTHROPIC_BODY }, call: messages(false) },
  {
    label: "responses-bridged",
    model: BRIDGED,
    ok: { nonStreamBody: CHAT_BODY },
    call: responses(false),
  },
  {
    label: "responses-bridged-stream",
    model: BRIDGED,
    ok: { streamEvents: CHAT_STREAM },
    call: responses(true),
  },
  {
    label: "count_tokens",
    model: ANTHROPIC,
    ok: { nonStreamBody: { input_tokens: 3 } },
    call: json("/v1/messages/count_tokens", (model) => ({ model, messages: [{ role: "user", content: "hi" }] })),
  },
  {
    label: "completions",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: json("/v1/completions", (model) => ({ model, prompt: "hi" })),
  },
  {
    label: "embeddings",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: json("/v1/embeddings", (model) => ({ model, input: "hi" })),
  },
  {
    label: "rerank",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: json("/v1/rerank", (model) => ({ model, query: "q", documents: ["a", "b"] })),
  },
  {
    label: "images-generations",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: json("/v1/images/generations", (model) => ({ model, prompt: "a cat" })),
  },
  {
    label: "images-edits",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: multipart("/v1/images/edits", "image", { prompt: "a hat" }),
  },
  {
    label: "audio-transcriptions",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: multipart("/v1/audio/transcriptions", "file"),
  },
  {
    label: "audio-translations",
    model: {},
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: multipart("/v1/audio/translations", "file"),
  },
  {
    label: "audio-speech",
    model: {},
    ok: { rawBody: "ID3-whole-audio", rawContentType: "audio/mpeg" },
    call: json("/v1/audio/speech", (model) => ({ model, input: "hello", voice: "alloy" })),
  },
  {
    label: "videos",
    model: { root: true },
    ok: { nonStreamBody: SINGLE_SHOT_BODY },
    call: json("/v1/videos", (model) => ({ model, prompt: "a boat" })),
  },
];
