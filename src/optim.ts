// AdamW with decoupled weight decay, gradient clipping and a cosine learning
// rate schedule with linear warm-up: the recipe used to train GPT-2 sized models.

import { MATRICES, views, type GPT, type ParamName } from "./model";
import type { Vec } from "./layers";

export interface AdamWOptions {
  beta1?: number;
  beta2?: number;
  eps?: number;
  weightDecay?: number;
}

export class AdamW {
  private readonly m: Vec;
  private readonly v: Vec;
  private t = 0;
  private readonly beta1: number;
  private readonly beta2: number;
  private readonly eps: number;
  private readonly weightDecay: number;

  constructor(private readonly model: GPT, options: AdamWOptions = {}) {
    this.m = new Float32Array(model.params.length);
    this.v = new Float32Array(model.params.length);
    this.beta1 = options.beta1 ?? 0.9;
    this.beta2 = options.beta2 ?? 0.95;
    this.eps = options.eps ?? 1e-8;
    this.weightDecay = options.weightDecay ?? 0.1;
  }

  get steps(): number {
    return this.t;
  }

  step(lr: number): void {
    this.t++;
    const { beta1, beta2, eps } = this;
    const correct1 = 1 - beta1 ** this.t;
    const correct2 = 1 - beta2 ** this.t;
    const params = this.model.w;
    const grads = this.model.g;
    const m = views(this.m, this.model.config);
    const v = views(this.v, this.model.config);
    for (const name of Object.keys(params) as ParamName[]) {
      // Norm gains, biases and nothing else are left out of weight decay.
      const decay = MATRICES.has(name) ? this.weightDecay : 0;
      const p = params[name], g = grads[name], mm = m[name], vv = v[name];
      for (let i = 0; i < p.length; i++) {
        mm[i] = beta1 * mm[i] + (1 - beta1) * g[i];
        vv[i] = beta2 * vv[i] + (1 - beta2) * g[i] * g[i];
        p[i] -= lr * ((mm[i] / correct1) / (Math.sqrt(vv[i] / correct2) + eps) + decay * p[i]);
      }
    }
  }
}

// Scales gradients down so their combined L2 norm is at most maxNorm.
// Returns the norm before clipping, which is worth logging.
export function clipGradients(grads: Vec, maxNorm: number): number {
  let sum = 0;
  for (let i = 0; i < grads.length; i++) sum += grads[i] * grads[i];
  const norm = Math.sqrt(sum);
  if (norm > maxNorm) {
    const scale = maxNorm / (norm + 1e-6);
    for (let i = 0; i < grads.length; i++) grads[i] *= scale;
  }
  return norm;
}

export function learningRate(step: number, { max, min, warmup, total }: { max: number; min: number; warmup: number; total: number }): number {
  if (step < warmup) return (max * (step + 1)) / warmup;
  if (step >= total) return min;
  const progress = (step - warmup) / Math.max(1, total - warmup);
  return min + 0.5 * (max - min) * (1 + Math.cos(Math.PI * progress));
}
