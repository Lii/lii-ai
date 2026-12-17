// Generates text from a trained checkpoint.
//
//   npm run generate -- --prompt "ROMEO:" --tokens 200 --temperature 0.8

import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { deserialize } from "../src/checkpoint";
import { generate } from "../src/generate";

const { values: args } = parseArgs({
  options: {
    model: { type: "string", default: "model/lii.bin" },
    prompt: { type: "string", default: "ROMEO:\n" },
    tokens: { type: "string", default: "200" },
    temperature: { type: "string", default: "0.8" },
    "top-k": { type: "string", default: "40" },
    seed: { type: "string" },
  },
});

const { model, tokenizer, metadata } = deserialize(readFileSync(String(args.model)));
console.error(`${model.parameterCount.toLocaleString()} parameters, validation loss ${metadata.valLoss?.toFixed(3)}\n`);

const prompt = String(args.prompt).replace(/\\n/g, "\n");
process.stdout.write(prompt);
const started = performance.now();
let count = 0;
for (const token of generate(model, tokenizer.encode(prompt), {
  maxTokens: Number(args.tokens),
  temperature: Number(args.temperature),
  topK: Number(args["top-k"]),
  seed: args.seed === undefined ? undefined : Number(args.seed),
})) {
  process.stdout.write(tokenizer.tokenBytes(token));
  count++;
}
console.error(`\n\n${count} tokens at ${(count / ((performance.now() - started) / 1000)).toFixed(0)} tokens/s`);
