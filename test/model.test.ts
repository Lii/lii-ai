import assert from "node:assert/strict";
import { test } from "node:test";
import { deserialize, serialize } from "../src/checkpoint";
import { generate, sample, Session } from "../src/generate";
import { GPT, parameterCount, type Config } from "../src/model";
import { AdamW, clipGradients, learningRate } from "../src/optim";
import { Rng } from "../src/rng";
import { Tokenizer } from "../src/tokenizer";

const config: Config = { vocabSize: 300, contextLength: 16, layers: 2, heads: 2, channels: 16 };

test("parameter count matches the architecture", () => {
  const { vocabSize: V, contextLength: T, layers: L, channels: C } = config;
  const perLayer = 2 * C + C * 3 * C + 3 * C + C * C + C + 2 * C + C * 4 * C + 4 * C + 4 * C * C + C;
  assert.equal(parameterCount(config), V * C + T * C + L * perLayer + 2 * C);
  assert.throws(() => GPT.create({ ...config, heads: 3 }), /divisible by heads/);
});

test("the key/value cache gives the same logits as a full forward pass", () => {
  const model = GPT.create(config, 5);
  const tokens = [1, 50, 299, 7, 7, 120, 3, 88];
  model.forward(tokens, 1, tokens.length);
  const session = new Session(model);
  tokens.forEach((token, t) => {
    const cached = session.push(token);
    const full = model.logitsAt(t);
    for (let i = 0; i < config.vocabSize; i++) assert.ok(Math.abs(cached[i] - full[i]) < 1e-4, `position ${t}, logit ${i}`);
  });
  assert.throws(() => session.push(config.vocabSize), /outside the vocabulary/);
});

test("a batch of sequences is the same as running them one by one", () => {
  const model = GPT.create(config, 9);
  const a = [5, 6, 7, 8], b = [100, 200, 3, 4];
  model.forward([...a, ...b], 2, 4);
  const batched = Array.from(model.logitsAt(7));
  model.forward(b, 1, 4);
  const alone = Array.from(model.logitsAt(3));
  batched.forEach((v, i) => assert.ok(Math.abs(v - alone[i]) < 1e-5));
});

test("sampling respects temperature, top-k and top-p, and is reproducible", () => {
  const logits = Float32Array.from([0, 5, 1, 4.9, -2]);
  assert.equal(sample(logits, new Rng(1), { temperature: 0 }), 1);
  for (let seed = 1; seed < 50; seed++) {
    assert.ok([1, 3].includes(sample(logits, new Rng(seed), { topK: 2 })));
    assert.ok([1, 3].includes(sample(logits, new Rng(seed), { topP: 0.9 })));
  }
  const draw = (seed: number) => Array.from({ length: 20 }, (_, i) => sample(logits, new Rng(seed + i)));
  assert.deepEqual(draw(42), draw(42));
});

test("generation keeps going past the context length", () => {
  const model = GPT.create(config, 2);
  const out = [...generate(model, [1, 2, 3], { maxTokens: 40, seed: 1, temperature: 1 })];
  assert.equal(out.length, 40);
  assert.ok(out.every((t) => t >= 0 && t < config.vocabSize));
});

test("checkpoints round-trip the model, the tokenizer and metadata", () => {
  const tokenizer = Tokenizer.train("the theme of the thesis is the theory ".repeat(20), config.vocabSize);
  const model = GPT.create({ ...config, vocabSize: tokenizer.vocabSize }, 4);
  const bytes = serialize(model, tokenizer, { step: 12, valLoss: 3.5 });
  const loaded = deserialize(bytes);
  assert.deepEqual(loaded.model.config, model.config);
  assert.deepEqual(Array.from(loaded.model.params), Array.from(model.params));
  assert.deepEqual(loaded.tokenizer.merges, tokenizer.merges);
  assert.equal(loaded.metadata.valLoss, 3.5);
  assert.throws(() => deserialize(bytes.subarray(0, bytes.length - 4)), /truncated/);
  assert.throws(() => deserialize(new Uint8Array(16)), /not a Lii AI checkpoint/);
});

test("training memorises a short sequence", () => {
  const small: Config = { vocabSize: 12, contextLength: 8, layers: 2, heads: 2, channels: 16 };
  const model = GPT.create(small, 1);
  const optimizer = new AdamW(model, { weightDecay: 0 });
  const sequence = [3, 1, 4, 1, 5, 9, 2, 6, 5];
  const inputs = sequence.slice(0, 8), targets = sequence.slice(1);
  let first = 0, loss = 0;
  for (let step = 0; step < 150; step++) {
    model.zeroGrad();
    loss = model.forward(inputs, 1, 8, targets);
    if (step === 0) first = loss;
    model.backward();
    clipGradients(model.grads, 1);
    optimizer.step(1e-2);
  }
  assert.ok(first > 2, `starts near ln(12) = 2.48, got ${first}`);
  assert.ok(loss < 0.05, `loss should approach zero, got ${loss}`);
  // And it now predicts the sequence greedily.
  const predicted = [...generate(model, inputs.slice(0, 1), { maxTokens: 7, temperature: 0, seed: 1 })];
  assert.deepEqual(predicted, targets.slice(0, 7));
});

test("learning rate warms up, then follows a cosine down to the minimum", () => {
  const schedule = { max: 1, min: 0.1, warmup: 10, total: 110 };
  assert.equal(learningRate(0, schedule), 0.1);
  assert.equal(learningRate(9, schedule), 1);
  assert.ok(Math.abs(learningRate(60, schedule) - 0.55) < 1e-9);
  assert.equal(learningRate(500, schedule), 0.1);
});

test("gradient clipping caps the global norm", () => {
  const grads = Float32Array.from([3, 4]);
  assert.equal(clipGradients(grads, 1), 5);
  assert.ok(Math.abs(Math.hypot(grads[0], grads[1]) - 1) < 1e-5);
});
