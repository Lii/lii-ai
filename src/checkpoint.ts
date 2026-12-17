// One file holds everything needed to run the model: the configuration, the
// tokenizer's merges and the weights. The same code reads it in Node and in
// the browser, from an ArrayBuffer.
//
//   "LIIA" | u32 version | u32 header length | header JSON | padding to 4 | float32 weights

import { GPT, parameterCount, validateConfig, type Config } from "./model";
import { Tokenizer } from "./tokenizer";

const MAGIC = "LIIA";
const VERSION = 1;

export interface Metadata {
  step?: number;
  trainLoss?: number;
  valLoss?: number;
  corpus?: string;
  [key: string]: unknown;
}

export interface Checkpoint {
  model: GPT;
  tokenizer: Tokenizer;
  metadata: Metadata;
}

export function serialize(model: GPT, tokenizer: Tokenizer, metadata: Metadata = {}): Uint8Array {
  if (tokenizer.vocabSize !== model.config.vocabSize) throw new Error("tokenizer and model disagree on vocabulary size");
  const header = new TextEncoder().encode(JSON.stringify({ config: model.config, merges: tokenizer.merges, metadata }));
  const start = Math.ceil((12 + header.length) / 4) * 4;
  const bytes = new Uint8Array(start + model.params.length * 4);
  const view = new DataView(bytes.buffer);
  bytes.set(new TextEncoder().encode(MAGIC), 0);
  view.setUint32(4, VERSION, true);
  view.setUint32(8, header.length, true);
  bytes.set(header, 12);
  for (let i = 0; i < model.params.length; i++) view.setFloat32(start + i * 4, model.params[i], true);
  return bytes;
}

export function deserialize(buffer: ArrayBuffer | Uint8Array): Checkpoint {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.length < 12 || new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) throw new Error("not a Lii AI checkpoint");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(4, true);
  if (version !== VERSION) throw new Error(`unsupported checkpoint version ${version}`);
  const headerLength = view.getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLength))) as {
    config: Config;
    merges: [number, number][];
    metadata: Metadata;
  };
  validateConfig(header.config);
  const start = Math.ceil((12 + headerLength) / 4) * 4;
  const count = parameterCount(header.config);
  if (bytes.length !== start + count * 4) throw new Error("checkpoint is truncated or has extra bytes");
  const params = new Float32Array(count);
  for (let i = 0; i < count; i++) params[i] = view.getFloat32(start + i * 4, true);
  const tokenizer = new Tokenizer(header.merges);
  if (tokenizer.vocabSize !== header.config.vocabSize) throw new Error("tokenizer and model disagree on vocabulary size");
  return { model: new GPT(header.config, params), tokenizer, metadata: header.metadata ?? {} };
}
