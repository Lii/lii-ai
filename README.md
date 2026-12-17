# Lii AI

[![CI](https://github.com/Lii/lii-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Lii/lii-ai/actions/workflows/ci.yml)

**[Try it in your browser](https://lii.github.io/lii-ai/)**

A small GPT language model written from scratch in TypeScript. The tokenizer, the transformer, backpropagation, the optimizer and the training loop are all here in about 1,000 readable lines, with no machine learning libraries and no runtime dependencies. The trained model runs in the browser, in a Web Worker, so nothing typed into the demo leaves the device.

It is trained on Shakespeare's plays, so it writes in their style and knows nothing else. It is deliberately tiny next to modern models: the point is that every step, including every gradient, is written out by hand and tested.

## What is inside

| File | What it does |
| --- | --- |
| `src/tokenizer.ts` | Byte-level BPE, as in GPT-2: learns merges from a corpus, encodes any string, decodes back exactly |
| `src/layers.ts` | Forward and backward passes for linear layers, layer norm, GELU, causal multi-head attention and softmax cross-entropy |
| `src/model.ts` | The GPT: embeddings, transformer blocks, a weight-tied output head, and backpropagation through all of it |
| `src/optim.ts` | AdamW with decoupled weight decay, gradient clipping, warm-up and a cosine learning rate schedule |
| `src/generate.ts` | Sampling with temperature, top-k and top-p, and a key/value cache for fast generation |
| `src/checkpoint.ts` | One binary file with the config, tokenizer and weights, read the same way in Node and the browser |
| `scripts/train.ts` | The training loop, with a held-out validation set, logging and checkpoints |
| `web/` | The demo page and its worker |

The architecture is GPT-2's, scaled down:

```
tokens ─► token embedding + position embedding
       ─► 4 × [ x + attention(layerNorm(x)) ; x + mlp(layerNorm(x)) ]
       ─► layerNorm ─► · token embeddingᵀ ─► next-token probabilities
```

| | |
| --- | --- |
| Parameters | 875,264 |
| Layers × heads | 4 × 4 |
| Width | 128 |
| Context | 128 tokens |
| Vocabulary | 512 tokens (256 bytes + 256 learned merges) |

## Results

The published model was trained by the **Train** workflow on a standard GitHub Actions runner: 1,100 steps of 8 × 128 tokens, about 0.9 million tokens seen, in 58 minutes on one CPU core.

| Step | Train loss | Validation loss |
| ---: | ---: | ---: |
| 0 | | 6.25 |
| 100 | 4.29 | 4.10 |
| 300 | 3.73 | 3.83 |
| 600 | 3.54 | 3.68 |
| 900 | 3.26 | 3.45 |
| 1,100 | 3.15 | **3.38** |

Loss is cross-entropy per token in nats. A model that has learned nothing scores ln 512 ≈ 6.24, which is where training starts. A validation loss of 3.38 is a perplexity of about 29: on text it has never seen, the model is as unsure as if it were choosing between 29 tokens instead of 512. The full log is in [`model/train-log.csv`](model/train-log.csv), and a sample of its writing in [`model/sample.txt`](model/sample.txt):

```
CLARENCE:
With, it do with me, and ints and sough heard,
In well thee to thee sild.

DUKE F Senry:
Warwo, to know, my lords, but he is nothine never!

LADY OKE OF YORK:
Why, what harm my lord? I'll Hown,
```

It has learned the shape of a play (speaker names in capitals, a colon, verse lines), common words and phrases ("my lord", "I'll", "what harm"), and half-invented names, which is about what 875,000 parameters and an hour of CPU should buy.

**The run is reproducible.** The same training run on a laptop and on the GitHub runner produced identical losses at every logged step, to four decimal places: the seeded data order, initialisation and arithmetic make the result a function of the code alone.

## How the maths is checked

There is no autograd, so the backward passes are the part most likely to be wrong, and the part most carefully tested.

- **Gradient checks.** `test/gradients.test.ts` nudges inputs and weights by ±10⁻⁶, measures how the loss moves, and requires the hand-written gradient to agree to a relative error under 10⁻⁵. It does this for every layer on its own and for the whole model end to end, in float64 so the comparison can be strict.
- **Causality.** Changing the last token must not change any earlier output.
- **The cache matches the model.** Generating with the key/value cache produces the same logits as a full forward pass, position by position.
- **Batching is invisible.** A sequence gives the same result alone or inside a batch.
- **It can learn.** A small model trained on one sequence drives the loss to near zero and then reproduces the sequence greedily.

## Run it

```sh
npm install
npm run download          # fetches the corpus and checks its SHA-256
npm run train             # about an hour on one CPU core
npm run generate -- --prompt "JULIET:" --temperature 0.8
npm run dev               # the browser demo, after copying model/lii.bin to web/public/
```

Training is single-threaded and takes about 3 seconds a step for a batch of 8 × 128 tokens. The **Train** workflow in GitHub Actions runs the same command on a fresh runner, commits the checkpoint and publishes the demo, so the published model is always one anyone can reproduce from this repository.

## Design notes

- **Layer-level backward passes, not autograd.** Each layer has a forward function that saves what it needs and a backward function that adds into gradient buffers. That is how [llm.c](https://github.com/karpathy/llm.c) is written, and it is faster and easier to read than a general autograd graph for a fixed architecture.
- **One flat buffer for all parameters.** Weights, gradients and both Adam moments live in four typed arrays with named views onto them, so the optimizer is one loop and a checkpoint is one write.
- **Matrix multiply is blocked by hand.** The inner kernel computes four rows at once so each loaded value is reused four times, which is worth about 25% in V8.
- **Weight tying.** The output layer reuses the token embedding, which saves 65,536 parameters and tends to help a small model generalise.
- **Deterministic by seed.** Initialisation, batches and sampling use a seeded generator, so a run can be repeated exactly.
- **Validation is held out.** The last tenth of the corpus is never trained on, and the checkpoint kept is the one with the best validation loss.

## Limits

This is a model for learning how language models work, not a chatbot. With under a million parameters and about an hour of one CPU core, it learns spelling, the shape of a play script, character names and some grammar, and then it rambles. The same code scales: more layers, more width and more data are only a change of numbers, but a model that is useful for real questions needs many orders of magnitude more compute than this repository spends.
