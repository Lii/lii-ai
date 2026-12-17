// Downloads the training corpus and checks it byte for byte against a pinned
// hash, so every training run starts from exactly the same text.
//
// Tiny Shakespeare: about 40,000 lines from Shakespeare's plays (public domain),
// as collected by Andrej Karpathy for char-rnn.

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt";
const SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed";
const PATH = "data/shakespeare.txt";

const hash = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

if (existsSync(PATH) && hash(readFileSync(PATH)) === SHA256) {
  console.log(`${PATH} is already here and verified`);
} else {
  const response = await fetch(URL);
  if (!response.ok) throw new Error(`download failed: ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (hash(bytes) !== SHA256) throw new Error("downloaded corpus does not match the pinned hash");
  mkdirSync("data", { recursive: true });
  writeFileSync(PATH, bytes);
  console.log(`saved ${bytes.length.toLocaleString()} bytes to ${PATH}`);
}
