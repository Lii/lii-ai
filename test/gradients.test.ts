// Every hand-written backward pass is checked against finite differences:
// nudge one input by ±h, see how the loss moves, and compare with the analytic
// gradient. Everything runs in float64 so the comparison can be strict.

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  attentionBackward, attentionForward, crossEntropyBackward, crossEntropyForward, geluBackward, geluForward,
  layerNormBackward, layerNormForward, linearBackward, linearForward,
} from "../src/layers";
import { GPT, type Config } from "../src/model";
import { Rng } from "../src/rng";

const rng = new Rng(7);
const random = (n: number, scale = 1) => Float64Array.from({ length: n }, () => rng.normal() * scale);

// A scalar loss: a fixed random projection of the output, so every output matters.
function check(name: string, inputs: Float64Array[], grads: Float64Array[], loss: () => number, analytic: () => void) {
  for (const g of grads) g.fill(0);
  analytic();
  const h = 1e-6;
  inputs.forEach((input, which) => {
    for (let i = 0; i < input.length; i += Math.max(1, Math.floor(input.length / 25))) {
      const original = input[i];
      input[i] = original + h;
      const up = loss();
      input[i] = original - h;
      const down = loss();
      input[i] = original;
      const numeric = (up - down) / (2 * h);
      const error = Math.abs(numeric - grads[which][i]) / Math.max(1e-6, Math.abs(numeric) + Math.abs(grads[which][i]));
      assert.ok(error < 1e-5, `${name}: input ${which}[${i}] numeric ${numeric} vs analytic ${grads[which][i]}`);
    }
  });
}

test("linear", () => {
  const [N, Cin, Cout] = [5, 4, 3];
  const x = random(N * Cin), w = random(Cin * Cout), b = random(Cout), probe = random(N * Cout);
  const y = new Float64Array(N * Cout);
  const [dx, dw, db] = [new Float64Array(x.length), new Float64Array(w.length), new Float64Array(b.length)];
  const loss = () => {
    linearForward(y, x, w, b, N, Cin, Cout);
    return y.reduce((sum, v, i) => sum + v * probe[i], 0);
  };
  check("linear", [x, w, b], [dx, dw, db], loss, () => {
    loss();
    linearBackward(dx, dw, db, probe, x, w, N, Cin, Cout);
  });
});

test("layer norm", () => {
  const [N, C] = [4, 6];
  const x = random(N * C, 2), w = random(C), b = random(C), probe = random(N * C);
  const y = new Float64Array(N * C), mean = new Float64Array(N), rstd = new Float64Array(N);
  const [dx, dw, db] = [new Float64Array(x.length), new Float64Array(C), new Float64Array(C)];
  const loss = () => {
    layerNormForward(y, mean, rstd, x, w, b, N, C);
    return y.reduce((sum, v, i) => sum + v * probe[i], 0);
  };
  check("layer norm", [x, w, b], [dx, dw, db], loss, () => {
    loss();
    layerNormBackward(dx, dw, db, probe, x, w, mean, rstd, N, C);
  });
});

test("gelu", () => {
  const n = 40;
  const x = random(n, 2), probe = random(n), y = new Float64Array(n), dx = new Float64Array(n);
  const loss = () => {
    geluForward(y, x, n);
    return y.reduce((sum, v, i) => sum + v * probe[i], 0);
  };
  check("gelu", [x], [dx], loss, () => {
    loss();
    geluBackward(dx, probe, x, n);
  });
});

test("causal attention", () => {
  const [B, T, C, H] = [2, 4, 6, 2];
  const qkv = random(B * T * 3 * C), probe = random(B * T * C);
  const out = new Float64Array(B * T * C), att = new Float64Array(B * H * T * T), dqkv = new Float64Array(qkv.length);
  const loss = () => {
    attentionForward(out, att, qkv, B, T, C, H);
    return out.reduce((sum, v, i) => sum + v * probe[i], 0);
  };
  check("attention", [qkv], [dqkv], loss, () => {
    loss();
    attentionBackward(dqkv, probe, qkv, att, new Float64Array(T), B, T, C, H);
  });
});

test("attention is causal: later tokens cannot change earlier outputs", () => {
  const [B, T, C, H] = [1, 5, 4, 2];
  const qkv = random(B * T * 3 * C);
  const before = new Float64Array(T * C), after = new Float64Array(T * C), att = new Float64Array(H * T * T);
  attentionForward(before, att, qkv, B, T, C, H);
  for (let i = 4 * 3 * C; i < 5 * 3 * C; i++) qkv[i] += 10; // change only the last position
  attentionForward(after, att, qkv, B, T, C, H);
  assert.deepEqual(after.subarray(0, 4 * C), before.subarray(0, 4 * C));
});

test("softmax cross-entropy", () => {
  const [N, V] = [3, 7];
  const logits = random(N * V), targets = [1, 6, 0], probs = new Float64Array(N * V), dlogits = new Float64Array(N * V);
  check("cross-entropy", [logits], [dlogits], () => crossEntropyForward(probs, logits, targets, N, V), () => {
    crossEntropyForward(probs, logits, targets, N, V);
    crossEntropyBackward(dlogits, probs, targets, N, V);
  });
});

test("the whole model, end to end", () => {
  const config: Config = { vocabSize: 11, contextLength: 6, layers: 2, heads: 2, channels: 8 };
  const model = GPT.create(config, 3, Float64Array);
  // Bigger than GPT-2's initialisation, so every path carries a gradient worth checking.
  for (let i = 0; i < model.params.length; i++) model.params[i] += rng.normal() * 0.3;
  const [B, T] = [2, 5];
  const tokens = Array.from({ length: B * T }, () => rng.int(config.vocabSize));
  const targets = Array.from({ length: B * T }, () => rng.int(config.vocabSize));
  const loss = () => model.forward(tokens, B, T, targets);
  check("model", [model.params as Float64Array], [model.grads as Float64Array], loss, () => {
    model.zeroGrad();
    loss();
    model.backward();
  });
});
