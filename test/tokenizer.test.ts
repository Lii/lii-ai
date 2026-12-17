import assert from "node:assert/strict";
import { test } from "node:test";
import { Tokenizer } from "../src/tokenizer";

const corpus = "the cat sat on the mat. the cat ate the rat. ".repeat(30);

test("learns merges for frequent pairs and compresses the text", () => {
  const tokenizer = Tokenizer.train(corpus, 265);
  assert.equal(tokenizer.vocabSize, 265);
  const ids = tokenizer.encode(corpus);
  assert.ok(ids.length < new TextEncoder().encode(corpus).length / 2, `only ${ids.length} tokens`);
  assert.equal(tokenizer.decode(tokenizer.encode(" the cat")), " the cat");
  // " the" is common enough to become a single token.
  assert.equal(tokenizer.encode(" the").length, 1);
});

test("any text round-trips, including bytes it never saw", () => {
  const tokenizer = Tokenizer.train(corpus, 300);
  for (const text of ["", "the cat", "Zebra! 42 ünïcödé 🦊\n\ttabs", "ab".repeat(100)]) {
    assert.equal(tokenizer.decode(tokenizer.encode(text)), text);
  }
});

test("training is deterministic and stops when nothing repeats", () => {
  assert.deepEqual(Tokenizer.train(corpus, 300).merges, Tokenizer.train(corpus, 300).merges);
  assert.ok(Tokenizer.train("abc", 1000).vocabSize < 1000);
  assert.throws(() => Tokenizer.train(corpus, 100), RangeError);
});

test("rejects merges that refer to tokens that do not exist yet", () => {
  assert.throws(() => new Tokenizer([[300, 1]]), /later token/);
});
