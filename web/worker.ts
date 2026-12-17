// Runs the model off the main thread, so the page stays responsive while it writes.

import { deserialize } from "../src/checkpoint";
import { sample, Session } from "../src/generate";
import type { GPT } from "../src/model";
import { Rng } from "../src/rng";
import type { Tokenizer } from "../src/tokenizer";

export type Request =
  | { type: "load"; url: string }
  | { type: "generate"; prompt: string; maxTokens: number; temperature: number; topK: number; seed: number }
  | { type: "stop" };

export interface Candidate {
  text: string;
  probability: number;
}

export type Reply =
  | { type: "ready"; parameters: number; layers: number; heads: number; channels: number; context: number; vocab: number; valLoss?: number; step?: number }
  | { type: "prompt"; tokens: string[] }
  | { type: "token"; text: string; candidates: Candidate[] }
  | { type: "done"; tokensPerSecond: number; stopped: boolean }
  | { type: "error"; message: string };

const post = (reply: Reply) => postMessage(reply);
let loaded: { model: GPT; tokenizer: Tokenizer } | null = null;
let running = 0;

async function load(url: string): Promise<void> {
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`could not download the model (${response.status})`);
    const { model, tokenizer, metadata } = deserialize(await response.arrayBuffer());
    loaded = { model, tokenizer };
    const c = model.config;
    post({
      type: "ready", parameters: model.parameterCount, layers: c.layers, heads: c.heads, channels: c.channels,
      context: c.contextLength, vocab: c.vocabSize, valLoss: metadata.valLoss, step: metadata.step,
    });
  } catch (error) {
    post({ type: "error", message: (error as Error).message });
  }
}

const visible = (tokenizer: Tokenizer, id: number) => new TextDecoder().decode(tokenizer.tokenBytes(id));

// The most likely next tokens after temperature, for the "what it is thinking" panel.
function candidates(logits: Float32Array | Float64Array, temperature: number, tokenizer: Tokenizer): Candidate[] {
  const t = Math.max(temperature, 0.05);
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  let total = 0;
  const probs = Array.from(logits, (v) => {
    const e = Math.exp((v - max) / t);
    total += e;
    return e;
  });
  return probs
    .map((p, id) => ({ id, p: p / total }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 6)
    .map(({ id, p }) => ({ text: visible(tokenizer, id), probability: p }));
}

async function run(request: Extract<Request, { type: "generate" }>): Promise<void> {
  if (!loaded) return;
  const job = ++running;
  const { model, tokenizer } = loaded;
  const T = model.config.contextLength;
  const session = new Session(model);
  const rng = new Rng(request.seed);
  const decoder = new TextDecoder();
  let history = tokenizer.encode(request.prompt).slice(-T);
  if (history.length === 0) history = tokenizer.encode("\n");
  post({ type: "prompt", tokens: history.map((id) => visible(tokenizer, id)) });
  let logits = session.logits;
  for (const id of history) logits = session.push(id);

  const started = performance.now();
  let produced = 0;
  for (; produced < request.maxTokens; produced++) {
    if (job !== running) break;
    const shown = candidates(logits, request.temperature, tokenizer);
    const next = sample(logits, rng, { temperature: request.temperature, topK: request.topK });
    post({ type: "token", text: decoder.decode(tokenizer.tokenBytes(next), { stream: true }), candidates: shown });
    history.push(next);
    if (session.position >= T) {
      // Keep the most recent half of the context and carry on.
      history = history.slice(-Math.floor(T / 2));
      session.reset();
      for (const id of history.slice(0, -1)) session.push(id);
    }
    logits = session.push(next);
    // Let a "stop" message in between tokens.
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  const seconds = (performance.now() - started) / 1000;
  post({ type: "done", tokensPerSecond: produced / Math.max(seconds, 1e-3), stopped: job !== running });
}

self.onmessage = (event: MessageEvent<Request>) => {
  const request = event.data;
  if (request.type === "load") void load(request.url);
  else if (request.type === "stop") running++;
  else void run(request);
};
