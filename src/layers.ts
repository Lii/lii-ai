// The building blocks of a GPT, each as a forward pass and a hand-written
// backward pass. There is no autograd: every gradient below is derived by
// hand and checked against finite differences in test/gradients.test.ts.
//
// Tensors are flat typed arrays in row-major order. Backward passes add into
// their gradient arrays (+=), so gradients from several uses of one tensor
// sum correctly; the caller zeroes them once per step.

export type Vec = Float32Array | Float64Array;

// out[M,N] = a[M,K] · b[K,N]. Four rows at a time, so each value of b
// loaded from memory is used four times.
export function matmul(out: Vec, a: Vec, b: Vec, M: number, K: number, N: number): void {
  out.fill(0, 0, M * N);
  let i = 0;
  for (; i + 3 < M; i += 4) {
    const o0 = i * N, o1 = o0 + N, o2 = o1 + N, o3 = o2 + N;
    const a0 = i * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    for (let k = 0; k < K; k++) {
      const v0 = a[a0 + k], v1 = a[a1 + k], v2 = a[a2 + k], v3 = a[a3 + k];
      const bk = k * N;
      for (let j = 0; j < N; j++) {
        const bv = b[bk + j];
        out[o0 + j] += v0 * bv;
        out[o1 + j] += v1 * bv;
        out[o2 + j] += v2 * bv;
        out[o3 + j] += v3 * bv;
      }
    }
  }
  for (; i < M; i++) {
    const oi = i * N, ai = i * K;
    for (let k = 0; k < K; k++) {
      const av = a[ai + k], bk = k * N;
      for (let j = 0; j < N; j++) out[oi + j] += av * b[bk + j];
    }
  }
}

// out[M,N] (+)= a[M,K] · b[N,K]ᵀ: every output is a dot product of two rows.
export function matmulBT(out: Vec, a: Vec, b: Vec, M: number, K: number, N: number, accumulate = false): void {
  for (let i = 0; i < M; i++) {
    const ai = i * K, oi = i * N;
    for (let j = 0; j < N; j++) {
      const bj = j * K;
      let sum = 0;
      for (let k = 0; k < K; k++) sum += a[ai + k] * b[bj + k];
      out[oi + j] = accumulate ? out[oi + j] + sum : sum;
    }
  }
}

// out[M,N] += a[K,M]ᵀ · b[K,N]. Used for weight gradients: inputsᵀ · output gradients.
export function matmulATAcc(out: Vec, a: Vec, b: Vec, M: number, K: number, N: number): void {
  for (let k = 0; k < K; k++) {
    const ak = k * M, bk = k * N;
    for (let i = 0; i < M; i++) {
      const av = a[ak + i];
      if (av === 0) continue;
      const oi = i * N;
      for (let j = 0; j < N; j++) out[oi + j] += av * b[bk + j];
    }
  }
}

// y[N,Cout] = x[N,Cin] · w[Cin,Cout] + bias.
export function linearForward(y: Vec, x: Vec, w: Vec, bias: Vec | null, N: number, Cin: number, Cout: number): void {
  matmul(y, x, w, N, Cin, Cout);
  if (!bias) return;
  for (let n = 0; n < N; n++) {
    const o = n * Cout;
    for (let j = 0; j < Cout; j++) y[o + j] += bias[j];
  }
}

export function linearBackward(
  dx: Vec, dw: Vec, dbias: Vec | null, dy: Vec, x: Vec, w: Vec, N: number, Cin: number, Cout: number,
): void {
  matmulBT(dx, dy, w, N, Cout, Cin, true); // dx += dy · wᵀ
  matmulATAcc(dw, x, dy, Cin, N, Cout); // dw += xᵀ · dy
  if (!dbias) return;
  for (let n = 0; n < N; n++) {
    const o = n * Cout;
    for (let j = 0; j < Cout; j++) dbias[j] += dy[o + j];
  }
}

const LN_EPS = 1e-5;

// Normalises each row to zero mean and unit variance, then scales and shifts.
// mean and rstd (1 / standard deviation) are kept for the backward pass.
export function layerNormForward(
  y: Vec, mean: Vec, rstd: Vec, x: Vec, w: Vec, b: Vec, N: number, C: number,
): void {
  for (let n = 0; n < N; n++) {
    const o = n * C;
    let m = 0;
    for (let i = 0; i < C; i++) m += x[o + i];
    m /= C;
    let v = 0;
    for (let i = 0; i < C; i++) v += (x[o + i] - m) ** 2;
    const s = 1 / Math.sqrt(v / C + LN_EPS);
    for (let i = 0; i < C; i++) y[o + i] = (x[o + i] - m) * s * w[i] + b[i];
    mean[n] = m;
    rstd[n] = s;
  }
}

export function layerNormBackward(
  dx: Vec, dw: Vec, db: Vec, dy: Vec, x: Vec, w: Vec, mean: Vec, rstd: Vec, N: number, C: number,
): void {
  for (let n = 0; n < N; n++) {
    const o = n * C, m = mean[n], s = rstd[n];
    // The normalised value depends on every input through the mean and variance,
    // which is where the two correction terms come from.
    let dnormMean = 0;
    let dnormNormMean = 0;
    for (let i = 0; i < C; i++) {
      const norm = (x[o + i] - m) * s;
      const dnorm = w[i] * dy[o + i];
      dnormMean += dnorm;
      dnormNormMean += dnorm * norm;
    }
    dnormMean /= C;
    dnormNormMean /= C;
    for (let i = 0; i < C; i++) {
      const norm = (x[o + i] - m) * s;
      const dnorm = w[i] * dy[o + i];
      dx[o + i] += (dnorm - dnormMean - norm * dnormNormMean) * s;
      dw[i] += dy[o + i] * norm;
      db[i] += dy[o + i];
    }
  }
}

const GELU_SCALE = Math.sqrt(2 / Math.PI);

// The tanh approximation of GELU, as in GPT-2.
export function geluForward(y: Vec, x: Vec, n: number): void {
  for (let i = 0; i < n; i++) {
    const v = x[i];
    y[i] = 0.5 * v * (1 + Math.tanh(GELU_SCALE * (v + 0.044715 * v * v * v)));
  }
}

export function geluBackward(dx: Vec, dy: Vec, x: Vec, n: number): void {
  for (let i = 0; i < n; i++) {
    const v = x[i];
    const t = Math.tanh(GELU_SCALE * (v + 0.044715 * v * v * v));
    const dt = (1 - t * t) * GELU_SCALE * (1 + 3 * 0.044715 * v * v);
    dx[i] += dy[i] * (0.5 * (1 + t) + 0.5 * v * dt);
  }
}

// Causal multi-head self-attention. qkv holds [B,T,3C]: queries, keys and values
// side by side. Each position attends only to itself and earlier positions.
// att keeps the softmax probabilities [B,H,T,T] for the backward pass.
export function attentionForward(
  out: Vec, att: Vec, qkv: Vec, B: number, T: number, C: number, H: number,
): void {
  const hs = C / H;
  const scale = 1 / Math.sqrt(hs);
  const C3 = 3 * C;
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const q = (b * T + t) * C3 + h * hs;
        const a = ((b * H + h) * T + t) * T;
        let max = -Infinity;
        for (let t2 = 0; t2 <= t; t2++) {
          const k = (b * T + t2) * C3 + C + h * hs;
          let dot = 0;
          for (let i = 0; i < hs; i++) dot += qkv[q + i] * qkv[k + i];
          dot *= scale;
          att[a + t2] = dot;
          if (dot > max) max = dot;
        }
        let sum = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const e = Math.exp(att[a + t2] - max);
          att[a + t2] = e;
          sum += e;
        }
        for (let t2 = 0; t2 <= t; t2++) att[a + t2] /= sum;
        for (let t2 = t + 1; t2 < T; t2++) att[a + t2] = 0;

        const o = (b * T + t) * C + h * hs;
        for (let i = 0; i < hs; i++) out[o + i] = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const v = (b * T + t2) * C3 + 2 * C + h * hs;
          const p = att[a + t2];
          for (let i = 0; i < hs; i++) out[o + i] += p * qkv[v + i];
        }
      }
    }
  }
}

// scratch must hold at least T values.
export function attentionBackward(
  dqkv: Vec, dout: Vec, qkv: Vec, att: Vec, scratch: Vec, B: number, T: number, C: number, H: number,
): void {
  const hs = C / H;
  const scale = 1 / Math.sqrt(hs);
  const C3 = 3 * C;
  const datt = scratch;
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const a = ((b * H + h) * T + t) * T;
        const o = (b * T + t) * C + h * hs;
        const q = (b * T + t) * C3 + h * hs;
        // Through the weighted sum of values.
        for (let t2 = 0; t2 <= t; t2++) {
          const v = (b * T + t2) * C3 + 2 * C + h * hs;
          let d = 0;
          for (let i = 0; i < hs; i++) {
            d += qkv[v + i] * dout[o + i];
            dqkv[v + i] += att[a + t2] * dout[o + i];
          }
          datt[t2] = d;
        }
        // Through the softmax: dscore = p * (dp - sum(p * dp)).
        let dot = 0;
        for (let t2 = 0; t2 <= t; t2++) dot += att[a + t2] * datt[t2];
        // Through the scaled dot products of queries and keys.
        for (let t2 = 0; t2 <= t; t2++) {
          const ds = att[a + t2] * (datt[t2] - dot) * scale;
          const k = (b * T + t2) * C3 + C + h * hs;
          for (let i = 0; i < hs; i++) {
            dqkv[q + i] += qkv[k + i] * ds;
            dqkv[k + i] += qkv[q + i] * ds;
          }
        }
      }
    }
  }
}

// Softmax over each row of logits, then the mean negative log likelihood of the
// targets. probs is overwritten with the softmax, which backward reuses.
export function crossEntropyForward(probs: Vec, logits: Vec, targets: ArrayLike<number>, N: number, V: number): number {
  let loss = 0;
  for (let n = 0; n < N; n++) {
    const o = n * V;
    let max = -Infinity;
    for (let i = 0; i < V; i++) if (logits[o + i] > max) max = logits[o + i];
    let sum = 0;
    for (let i = 0; i < V; i++) {
      const e = Math.exp(logits[o + i] - max);
      probs[o + i] = e;
      sum += e;
    }
    for (let i = 0; i < V; i++) probs[o + i] /= sum;
    loss -= Math.log(probs[o + targets[n]]);
  }
  return loss / N;
}

// dlogits = (softmax - one hot) / N, written in place of probs' copy.
export function crossEntropyBackward(dlogits: Vec, probs: Vec, targets: ArrayLike<number>, N: number, V: number): void {
  for (let n = 0; n < N; n++) {
    const o = n * V;
    for (let i = 0; i < V; i++) dlogits[o + i] = probs[o + i] / N;
    dlogits[o + targets[n]] -= 1 / N;
  }
}
