// Trains Lii AI on a text corpus and writes a checkpoint.
//
//   npm run train -- --corpus data/shakespeare.txt --steps 3000 --out model/lii.bin

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { parseArgs } from "node:util";
import { serialize } from "../src/checkpoint";
import { generate } from "../src/generate";
import { GPT, type Config } from "../src/model";
import { AdamW, clipGradients, learningRate } from "../src/optim";
import { Rng } from "../src/rng";
import { Tokenizer } from "../src/tokenizer";

const { values: args } = parseArgs({
  options: {
    corpus: { type: "string", default: "data/shakespeare.txt" },
    out: { type: "string", default: "model/lii.bin" },
    log: { type: "string", default: "model/train-log.csv" },
    vocab: { type: "string", default: "512" },
    layers: { type: "string", default: "4" },
    heads: { type: "string", default: "4" },
    channels: { type: "string", default: "128" },
    context: { type: "string", default: "128" },
    batch: { type: "string", default: "8" },
    steps: { type: "string", default: "2000" },
    lr: { type: "string", default: "3e-3" },
    warmup: { type: "string", default: "100" },
    "eval-every": { type: "string", default: "100" },
    seed: { type: "string", default: "1337" },
  },
});

const int = (name: keyof typeof args) => Number.parseInt(String(args[name]), 10);
const text = readFileSync(String(args.corpus), "utf8");

let started = performance.now();
const tokenizer = Tokenizer.train(text, int("vocab"));
const tokens = Uint16Array.from(tokenizer.encode(text));
console.log(
  `tokenizer: ${tokenizer.vocabSize} tokens learned in ${((performance.now() - started) / 1000).toFixed(1)}s; ` +
    `${text.length.toLocaleString()} characters -> ${tokens.length.toLocaleString()} tokens ` +
    `(${(text.length / tokens.length).toFixed(2)} characters per token)`,
);

// The last tenth is held out to measure how well the model generalises.
const split = Math.floor(tokens.length * 0.9);
const train = tokens.subarray(0, split);
const val = tokens.subarray(split);

const config: Config = {
  vocabSize: tokenizer.vocabSize,
  contextLength: int("context"),
  layers: int("layers"),
  heads: int("heads"),
  channels: int("channels"),
};
const B = int("batch");
const T = config.contextLength;
const steps = int("steps");
const evalEvery = int("eval-every");
const model = GPT.create(config, int("seed"));
const optimizer = new AdamW(model, { weightDecay: 0.1 });
const rng = new Rng(int("seed"));
const schedule = { max: Number(args.lr), min: Number(args.lr) / 10, warmup: int("warmup"), total: steps };
console.log(`model: ${model.parameterCount.toLocaleString()} parameters, ${JSON.stringify(config)}, batch ${B} x ${T}`);

const inputs = new Int32Array(B * T);
const targets = new Int32Array(B * T);
function batch(source: Uint16Array, pick: () => number): void {
  for (let b = 0; b < B; b++) {
    const start = pick();
    for (let t = 0; t < T; t++) {
      inputs[b * T + t] = source[start + t];
      targets[b * T + t] = source[start + t + 1];
    }
  }
}

// The same evenly spaced validation windows every time, so losses are comparable.
const evalBatches = 8;
function validationLoss(): number {
  let total = 0;
  const stride = Math.floor((val.length - T - 1) / (evalBatches * B));
  for (let e = 0; e < evalBatches; e++) {
    let k = e * B;
    batch(val, () => stride * k++);
    total += model.forward(inputs, B, T, targets);
  }
  return total / evalBatches;
}

function preview(): string {
  const prompt = tokenizer.encode("ROMEO:\n");
  return tokenizer.decode([...prompt, ...generate(model, prompt, { maxTokens: 60, temperature: 0.8, topK: 40, seed: 7 })]);
}

for (const path of [String(args.out), String(args.log)]) {
  if (!existsSync(dirname(path))) mkdirSync(dirname(path), { recursive: true });
}
const log = ["step,train_loss,val_loss,lr,grad_norm,ms_per_step"];
let best = Infinity;
let smoothed = NaN;
started = performance.now();

for (let step = 0; step <= steps; step++) {
  if (step % evalEvery === 0 || step === steps) {
    const valLoss = validationLoss();
    const elapsed = (performance.now() - started) / 60000;
    console.log(`step ${step}: val loss ${valLoss.toFixed(4)}, train loss ${smoothed.toFixed(4)} (${elapsed.toFixed(1)} min)`);
    log.push(`${step},${Number.isNaN(smoothed) ? "" : smoothed.toFixed(4)},${valLoss.toFixed(4)},,,`);
    if (valLoss < best) {
      best = valLoss;
      const meta = { step, trainLoss: smoothed, valLoss, corpus: String(args.corpus).split("/").pop() };
      writeFileSync(String(args.out), serialize(model, tokenizer, meta));
    }
    if (step > 0) console.log(`  ${JSON.stringify(preview())}`);
    writeFileSync(String(args.log), `${log.join("\n")}\n`);
    if (step === steps) break;
  }

  const t0 = performance.now();
  batch(train, () => rng.int(train.length - T - 1));
  model.zeroGrad();
  const loss = model.forward(inputs, B, T, targets);
  model.backward();
  const norm = clipGradients(model.grads, 1);
  const lr = learningRate(step, schedule);
  optimizer.step(lr);
  const ms = performance.now() - t0;
  smoothed = Number.isNaN(smoothed) ? loss : 0.95 * smoothed + 0.05 * loss;
  log.push(`${step},${loss.toFixed(4)},,${lr.toExponential(3)},${norm.toFixed(3)},${ms.toFixed(0)}`);
  if (step % 10 === 0) {
    console.log(`step ${step}: loss ${loss.toFixed(4)}, lr ${lr.toExponential(2)}, grad norm ${norm.toFixed(2)}, ${ms.toFixed(0)} ms`);
  }
}
console.log(`done. best validation loss ${best.toFixed(4)}; checkpoint at ${args.out}`);
