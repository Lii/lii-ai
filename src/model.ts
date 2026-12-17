// A GPT: token and position embeddings, a stack of transformer blocks, and a
// language-model head that shares its weights with the token embedding.
//
//   x = wte[token] + wpe[position]
//   for each block:  x = x + attention(layerNorm(x))
//                    x = x + mlp(layerNorm(x))
//   logits = layerNorm(x) · wteᵀ

import {
  attentionBackward, attentionForward, crossEntropyBackward, crossEntropyForward, geluBackward, geluForward,
  layerNormBackward, layerNormForward, linearBackward, linearForward, matmul, matmulATAcc, matmulBT, type Vec,
} from "./layers";
import { Rng } from "./rng";

export interface Config {
  vocabSize: number;
  // Longest sequence the model can see at once.
  contextLength: number;
  layers: number;
  heads: number;
  // Width of every token's vector. Must divide evenly by heads.
  channels: number;
}

type ArrayType = Float32ArrayConstructor | Float64ArrayConstructor;

// Every parameter tensor, in storage order. Per-layer tensors are stacked [L, ...].
function shapes({ vocabSize: V, contextLength: T, layers: L, channels: C }: Config) {
  return {
    wte: [V, C], wpe: [T, C],
    ln1w: [L, C], ln1b: [L, C], qkvw: [L, C, 3 * C], qkvb: [L, 3 * C], attprojw: [L, C, C], attprojb: [L, C],
    ln2w: [L, C], ln2b: [L, C], fcw: [L, C, 4 * C], fcb: [L, 4 * C], fcprojw: [L, 4 * C, C], fcprojb: [L, C],
    lnfw: [C], lnfb: [C],
  } as const;
}

export type ParamName = keyof ReturnType<typeof shapes>;
export type Tensors = Record<ParamName, Vec>;

const size = (shape: readonly number[]) => shape.reduce((a, b) => a * b, 1);

// One flat buffer, with a named view onto each tensor inside it.
export function views(buffer: Vec, config: Config): Tensors {
  const out = {} as Tensors;
  let offset = 0;
  for (const [name, shape] of Object.entries(shapes(config)) as [ParamName, readonly number[]][]) {
    out[name] = buffer.subarray(offset, offset + size(shape));
    offset += size(shape);
  }
  return out;
}

export function parameterCount(config: Config): number {
  return Object.values(shapes(config)).reduce((sum, shape) => sum + size(shape), 0);
}

// Which tensors are matrices. Only these get weight decay.
export const MATRICES: ReadonlySet<ParamName> = new Set(["wte", "wpe", "qkvw", "attprojw", "fcw", "fcprojw"]);

export function validateConfig(config: Config): void {
  for (const [key, value] of Object.entries(config)) {
    if (!Number.isInteger(value) || value < 1) throw new RangeError(`${key} must be a positive whole number`);
  }
  if (config.channels % config.heads !== 0) throw new RangeError("channels must be divisible by heads");
}

// Activations from the forward pass, kept for the backward pass. Sized for
// B·T tokens; smaller batches use the front of each array.
class Activations {
  readonly encoded; readonly ln1; readonly ln1Mean; readonly ln1Rstd; readonly qkv; readonly atty; readonly att;
  readonly attproj; readonly residual2; readonly ln2; readonly ln2Mean; readonly ln2Rstd; readonly fch;
  readonly fchGelu; readonly fcproj; readonly residual3; readonly lnf; readonly lnfMean; readonly lnfRstd;
  readonly logits; readonly probs;

  constructor(readonly tokens: number, c: Config, Type: ArrayType) {
    const { layers: L, channels: C, heads: H, vocabSize: V, contextLength: T } = c;
    const N = tokens;
    this.encoded = new Type(N * C);
    this.ln1 = new Type(L * N * C);
    this.ln1Mean = new Type(L * N);
    this.ln1Rstd = new Type(L * N);
    this.qkv = new Type(L * N * 3 * C);
    this.atty = new Type(L * N * C);
    // [L, B, H, T, T] with B * T = N and T at most the context length.
    this.att = new Type(L * N * H * Math.min(N, T));
    this.attproj = new Type(L * N * C);
    this.residual2 = new Type(L * N * C);
    this.ln2 = new Type(L * N * C);
    this.ln2Mean = new Type(L * N);
    this.ln2Rstd = new Type(L * N);
    this.fch = new Type(L * N * 4 * C);
    this.fchGelu = new Type(L * N * 4 * C);
    this.fcproj = new Type(L * N * C);
    this.residual3 = new Type(L * N * C);
    this.lnf = new Type(N * C);
    this.lnfMean = new Type(N);
    this.lnfRstd = new Type(N);
    this.logits = new Type(N * V);
    this.probs = new Type(N * V);
  }
}

export class GPT {
  readonly params: Vec;
  readonly grads: Vec;
  readonly w: Tensors;
  readonly g: Tensors;
  private acts: Activations | null = null;
  private gradActs: Activations | null = null;
  private last: { tokens: ArrayLike<number>; targets: ArrayLike<number>; B: number; T: number } | null = null;
  private shape = { B: 1, T: 1 };

  constructor(readonly config: Config, params?: Vec, private readonly Type: ArrayType = Float32Array) {
    validateConfig(config);
    const count = parameterCount(config);
    if (params && params.length !== count) throw new RangeError(`expected ${count} parameters, got ${params.length}`);
    this.params = params ?? new Type(count);
    this.grads = new Type(count);
    this.w = views(this.params, config);
    this.g = views(this.grads, config);
  }

  // GPT-2's initialisation: small normal weights, with the projections that
  // feed the residual stream scaled down by the depth so it does not grow.
  static create(config: Config, seed = 1337, Type: ArrayType = Float32Array): GPT {
    const model = new GPT(config, undefined, Type);
    const rng = new Rng(seed);
    const { w } = model;
    const fill = (t: Vec, std: number) => { for (let i = 0; i < t.length; i++) t[i] = rng.normal() * std; };
    const residualStd = 0.02 / Math.sqrt(2 * config.layers);
    fill(w.wte, 0.02);
    fill(w.wpe, 0.01);
    fill(w.qkvw, 0.02);
    fill(w.attprojw, residualStd);
    fill(w.fcw, 0.02);
    fill(w.fcprojw, residualStd);
    w.ln1w.fill(1);
    w.ln2w.fill(1);
    w.lnfw.fill(1);
    return model;
  }

  get parameterCount(): number {
    return this.params.length;
  }

  // Runs B sequences of T tokens. With targets, returns the mean cross-entropy
  // loss and remembers everything backward() needs. logitsAt() reads the logits.
  forward(tokens: ArrayLike<number>, B: number, T: number, targets?: ArrayLike<number>): number {
    const { vocabSize: V, contextLength, layers: L, channels: C, heads: H } = this.config;
    if (T > contextLength) throw new RangeError(`sequence of ${T} is longer than the context of ${contextLength}`);
    if (tokens.length < B * T) throw new RangeError("not enough tokens for B * T");
    const N = B * T;
    this.shape = { B, T };
    if (!this.acts || this.acts.tokens < N) this.acts = new Activations(N, this.config, this.Type);
    const a = this.acts;
    const w = this.w;

    for (let n = 0; n < N; n++) {
      const token = tokens[n];
      if (!(token >= 0 && token < V)) throw new RangeError(`token ${token} is outside the vocabulary`);
      const t = n % T;
      for (let i = 0; i < C; i++) a.encoded[n * C + i] = w.wte[token * C + i] + w.wpe[t * C + i];
    }

    let residual: Vec = a.encoded;
    for (let l = 0; l < L; l++) {
      const s = this.slices(l, N);
      layerNormForward(s.ln1, s.ln1Mean, s.ln1Rstd, residual, s.ln1w, s.ln1b, N, C);
      linearForward(s.qkv, s.ln1, s.qkvw, s.qkvb, N, C, 3 * C);
      attentionForward(s.atty, s.att, s.qkv, B, T, C, H);
      linearForward(s.attproj, s.atty, s.attprojw, s.attprojb, N, C, C);
      for (let i = 0; i < N * C; i++) s.residual2[i] = residual[i] + s.attproj[i];
      layerNormForward(s.ln2, s.ln2Mean, s.ln2Rstd, s.residual2, s.ln2w, s.ln2b, N, C);
      linearForward(s.fch, s.ln2, s.fcw, s.fcb, N, C, 4 * C);
      geluForward(s.fchGelu, s.fch, N * 4 * C);
      linearForward(s.fcproj, s.fchGelu, s.fcprojw, s.fcprojb, N, 4 * C, C);
      for (let i = 0; i < N * C; i++) s.residual3[i] = s.residual2[i] + s.fcproj[i];
      residual = s.residual3;
    }
    layerNormForward(a.lnf, a.lnfMean, a.lnfRstd, residual, w.lnfw, w.lnfb, N, C);
    matmulBT(a.logits, a.lnf, w.wte, N, C, V);

    if (!targets) {
      this.last = null;
      return NaN;
    }
    this.last = { tokens, targets, B, T };
    return crossEntropyForward(a.probs, a.logits, targets, N, V);
  }

  // The logits at position index (b * T + t) of the last forward pass.
  logitsAt(index: number): Vec {
    if (!this.acts) throw new Error("call forward first");
    const V = this.config.vocabSize;
    return this.acts.logits.subarray(index * V, (index + 1) * V);
  }

  // Adds the gradient of the last forward pass's loss to this.grads.
  backward(): void {
    if (!this.last || !this.acts) throw new Error("backward needs a forward pass with targets");
    const { tokens, targets, B, T } = this.last;
    this.shape = { B, T };
    const { vocabSize: V, layers: L, channels: C, heads: H } = this.config;
    const N = B * T;
    if (!this.gradActs || this.gradActs.tokens < this.acts.tokens) {
      this.gradActs = new Activations(this.acts.tokens, this.config, this.Type);
    }
    const a = this.acts;
    const d = this.gradActs;
    const w = this.w;
    const g = this.g;
    // Gradient activations accumulate, so they start from zero every step.
    for (const array of Object.values(d)) if (typeof array !== "number") (array as Vec).fill(0);

    crossEntropyBackward(d.logits, a.probs, targets, N, V);
    matmul(d.lnf, d.logits, w.wte, N, V, C); // dlnf = dlogits · wte
    matmulATAcc(g.wte, d.logits, a.lnf, V, N, C); // the tied head's share of dwte

    const lastResidual = L > 0 ? this.slices(L - 1, N).residual3 : a.encoded;
    const dResidualOut = L > 0 ? this.slices(L - 1, N, d).residual3 : d.encoded;
    layerNormBackward(dResidualOut, g.lnfw, g.lnfb, d.lnf, lastResidual, w.lnfw, a.lnfMean, a.lnfRstd, N, C);

    const scratch = new this.Type(T);
    for (let l = L - 1; l >= 0; l--) {
      const s = this.slices(l, N);
      const ds = this.slices(l, N, d);
      const gs = this.paramSlices(l, g);
      const residual = l === 0 ? a.encoded : this.slices(l - 1, N).residual3;
      const dResidual = l === 0 ? d.encoded : this.slices(l - 1, N, d).residual3;

      // x3 = x2 + mlp(x2): the gradient flows to x2 directly and through the MLP.
      for (let i = 0; i < N * C; i++) ds.residual2[i] += ds.residual3[i];
      linearBackward(ds.fchGelu, gs.fcprojw, gs.fcprojb, ds.residual3, s.fchGelu, s.fcprojw, N, 4 * C, C);
      geluBackward(ds.fch, ds.fchGelu, s.fch, N * 4 * C);
      linearBackward(ds.ln2, gs.fcw, gs.fcb, ds.fch, s.ln2, s.fcw, N, C, 4 * C);
      layerNormBackward(ds.residual2, gs.ln2w, gs.ln2b, ds.ln2, s.residual2, s.ln2w, s.ln2Mean, s.ln2Rstd, N, C);

      // x2 = x + attention(x).
      for (let i = 0; i < N * C; i++) dResidual[i] += ds.residual2[i];
      linearBackward(ds.atty, gs.attprojw, gs.attprojb, ds.residual2, s.atty, s.attprojw, N, C, C);
      attentionBackward(ds.qkv, ds.atty, s.qkv, s.att, scratch, B, T, C, H);
      linearBackward(ds.ln1, gs.qkvw, gs.qkvb, ds.qkv, s.ln1, s.qkvw, N, C, 3 * C);
      layerNormBackward(dResidual, gs.ln1w, gs.ln1b, ds.ln1, residual, s.ln1w, s.ln1Mean, s.ln1Rstd, N, C);
    }

    for (let n = 0; n < N; n++) {
      const token = tokens[n];
      const t = n % T;
      for (let i = 0; i < C; i++) {
        g.wte[token * C + i] += d.encoded[n * C + i];
        g.wpe[t * C + i] += d.encoded[n * C + i];
      }
    }
  }

  zeroGrad(): void {
    this.grads.fill(0);
  }

  // Layer l's activations, viewed for N tokens, plus its parameters.
  private slices(l: number, N: number, acts: Activations = this.acts!) {
    const C = this.config.channels;
    const H = this.config.heads;
    const { B, T } = this.shape;
    const v = (array: Vec, width: number) => array.subarray(l * N * width, (l + 1) * N * width);
    const attSize = B * H * T * T;
    return {
      ...this.paramSlices(l, this.w),
      ln1: v(acts.ln1, C), ln1Mean: v(acts.ln1Mean, 1), ln1Rstd: v(acts.ln1Rstd, 1),
      qkv: v(acts.qkv, 3 * C), atty: v(acts.atty, C), att: acts.att.subarray(l * attSize, (l + 1) * attSize),
      attproj: v(acts.attproj, C), residual2: v(acts.residual2, C), ln2: v(acts.ln2, C),
      ln2Mean: v(acts.ln2Mean, 1), ln2Rstd: v(acts.ln2Rstd, 1), fch: v(acts.fch, 4 * C),
      fchGelu: v(acts.fchGelu, 4 * C), fcproj: v(acts.fcproj, C), residual3: v(acts.residual3, C),
    };
  }

  private paramSlices(l: number, t: Tensors) {
    const C = this.config.channels;
    const v = (array: Vec, width: number) => array.subarray(l * width, (l + 1) * width);
    return {
      ln1w: v(t.ln1w, C), ln1b: v(t.ln1b, C), qkvw: v(t.qkvw, C * 3 * C), qkvb: v(t.qkvb, 3 * C),
      attprojw: v(t.attprojw, C * C), attprojb: v(t.attprojb, C), ln2w: v(t.ln2w, C), ln2b: v(t.ln2b, C),
      fcw: v(t.fcw, C * 4 * C), fcb: v(t.fcb, 4 * C), fcprojw: v(t.fcprojw, 4 * C * C), fcprojb: v(t.fcprojb, C),
    };
  }
}
