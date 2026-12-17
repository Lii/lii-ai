// Text generation. A key/value cache keeps each layer's keys and values for
// the tokens seen so far, so producing the next token costs one position of
// work instead of re-running the whole sequence.

import { geluForward, layerNormForward, linearForward, matmulBT, type Vec } from "./layers";
import type { GPT } from "./model";
import { Rng } from "./rng";

export interface SampleOptions {
  // Below 1 sharpens the distribution towards likely tokens; above 1 flattens it.
  temperature?: number;
  // Only the k most likely tokens are considered. 0 means all of them.
  topK?: number;
  // Only the smallest set of tokens whose probabilities add up to p.
  topP?: number;
}

// Picks a token from logits. With temperature 0 it is always the most likely one.
export function sample(logits: ArrayLike<number>, rng: Rng, { temperature = 1, topK = 0, topP = 1 }: SampleOptions = {}): number {
  const V = logits.length;
  if (temperature <= 0) {
    let best = 0;
    for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  let order = Array.from({ length: V }, (_, i) => i).sort((a, b) => logits[b] - logits[a]);
  if (topK > 0) order = order.slice(0, topK);
  const max = logits[order[0]];
  let probs = order.map((i) => Math.exp((logits[i] - max) / temperature));
  let total = probs.reduce((a, b) => a + b, 0);
  if (topP < 1) {
    let kept = 0;
    let cumulative = 0;
    while (kept < probs.length && cumulative < topP * total) cumulative += probs[kept++];
    order = order.slice(0, kept);
    probs = probs.slice(0, kept);
    total = cumulative;
  }
  let r = rng.next() * total;
  for (let i = 0; i < order.length; i++) {
    r -= probs[i];
    if (r <= 0) return order[i];
  }
  return order[order.length - 1];
}

export class Session {
  private readonly keys: Vec;
  private readonly values: Vec;
  private length = 0;
  private readonly x: Vec;
  private readonly ln: Vec;
  private readonly qkv: Vec;
  private readonly y: Vec;
  private readonly proj: Vec;
  private readonly fc: Vec;
  private readonly fcGelu: Vec;
  private readonly scores: Vec;
  private readonly stat = new Float64Array(2);
  readonly logits: Vec;

  constructor(private readonly model: GPT) {
    const { layers: L, contextLength: T, channels: C, vocabSize: V } = model.config;
    this.keys = new Float32Array(L * T * C);
    this.values = new Float32Array(L * T * C);
    this.x = new Float32Array(C);
    this.ln = new Float32Array(C);
    this.qkv = new Float32Array(3 * C);
    this.y = new Float32Array(C);
    this.proj = new Float32Array(C);
    this.fc = new Float32Array(4 * C);
    this.fcGelu = new Float32Array(4 * C);
    this.scores = new Float32Array(T);
    this.logits = new Float32Array(V);
  }

  get position(): number {
    return this.length;
  }

  reset(): void {
    this.length = 0;
  }

  // Feeds one token and returns the logits for the token after it.
  push(token: number): Vec {
    const { model } = this;
    const { layers: L, contextLength: T, channels: C, heads: H, vocabSize: V } = model.config;
    if (this.length >= T) throw new RangeError("context is full; reset and replay the recent tokens");
    if (!(token >= 0 && token < V)) throw new RangeError(`token ${token} is outside the vocabulary`);
    const w = model.w;
    const p = this.length;
    const hs = C / H;
    const scale = 1 / Math.sqrt(hs);
    const [mean, rstd] = [this.stat.subarray(0, 1), this.stat.subarray(1, 2)];

    for (let i = 0; i < C; i++) this.x[i] = w.wte[token * C + i] + w.wpe[p * C + i];
    for (let l = 0; l < L; l++) {
      const at = (t: Vec, width: number) => t.subarray(l * width, (l + 1) * width);
      layerNormForward(this.ln, mean, rstd, this.x, at(w.ln1w, C), at(w.ln1b, C), 1, C);
      linearForward(this.qkv, this.ln, at(w.qkvw, C * 3 * C), at(w.qkvb, 3 * C), 1, C, 3 * C);
      const cache = l * T * C;
      this.keys.set(this.qkv.subarray(C, 2 * C), cache + p * C);
      this.values.set(this.qkv.subarray(2 * C, 3 * C), cache + p * C);
      for (let h = 0; h < H; h++) {
        let max = -Infinity;
        for (let t = 0; t <= p; t++) {
          let dot = 0;
          for (let i = 0; i < hs; i++) dot += this.qkv[h * hs + i] * this.keys[cache + t * C + h * hs + i];
          this.scores[t] = dot * scale;
          if (this.scores[t] > max) max = this.scores[t];
        }
        let sum = 0;
        for (let t = 0; t <= p; t++) sum += this.scores[t] = Math.exp(this.scores[t] - max);
        for (let i = 0; i < hs; i++) {
          let acc = 0;
          for (let t = 0; t <= p; t++) acc += this.scores[t] * this.values[cache + t * C + h * hs + i];
          this.y[h * hs + i] = acc / sum;
        }
      }
      linearForward(this.proj, this.y, at(w.attprojw, C * C), at(w.attprojb, C), 1, C, C);
      for (let i = 0; i < C; i++) this.x[i] += this.proj[i];
      layerNormForward(this.ln, mean, rstd, this.x, at(w.ln2w, C), at(w.ln2b, C), 1, C);
      linearForward(this.fc, this.ln, at(w.fcw, C * 4 * C), at(w.fcb, 4 * C), 1, C, 4 * C);
      geluForward(this.fcGelu, this.fc, 4 * C);
      linearForward(this.proj, this.fcGelu, at(w.fcprojw, 4 * C * C), at(w.fcprojb, C), 1, 4 * C, C);
      for (let i = 0; i < C; i++) this.x[i] += this.proj[i];
    }
    layerNormForward(this.ln, mean, rstd, this.x, w.lnfw, w.lnfb, 1, C);
    matmulBT(this.logits, this.ln, w.wte, 1, C, V);
    this.length++;
    return this.logits;
  }
}

export interface GenerateOptions extends SampleOptions {
  maxTokens: number;
  seed?: number;
}

// Yields one token at a time after reading the prompt. When the context
// fills up, it keeps the most recent half and carries on.
export function* generate(model: GPT, prompt: readonly number[], options: GenerateOptions): Generator<number> {
  const T = model.config.contextLength;
  const session = new Session(model);
  const rng = new Rng(options.seed ?? Date.now());
  let history = prompt.length > 0 ? prompt.slice(-T) : [0];
  let logits: Vec = session.logits;
  for (const token of history) logits = session.push(token);
  for (let n = 0; n < options.maxTokens; n++) {
    const next = sample(logits, rng, options);
    yield next;
    history = [...history, next];
    if (session.position >= T) {
      history = history.slice(-Math.floor(T / 2));
      session.reset();
      for (const token of history.slice(0, -1)) session.push(token);
    }
    logits = session.push(next);
  }
}
