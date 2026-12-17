// Byte-level byte pair encoding, the scheme GPT-2 uses. Every string can be
// encoded, because the base vocabulary is the 256 possible bytes; training
// then learns merges of frequent neighbouring tokens into new ones.

// Splits text into word-like pieces first, so merges never cross a word and
// its leading space: " the" can become one token, "e t" never will.
const PIECES = /'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

const encoder = new TextEncoder();
const pairKey = (a: number, b: number): number => a * 65536 + b;

export class Tokenizer {
  // merges[i] = [a, b] makes token 256 + i.
  readonly merges: readonly (readonly [number, number])[];
  private readonly ranks = new Map<number, number>();
  private readonly bytes: Uint8Array[] = [];
  private readonly cache = new Map<string, number[]>();

  constructor(merges: readonly (readonly [number, number])[]) {
    this.merges = merges;
    for (let i = 0; i < 256; i++) this.bytes.push(Uint8Array.of(i));
    merges.forEach(([a, b], rank) => {
      if (a >= 256 + rank || b >= 256 + rank) throw new Error(`merge ${rank} refers to a later token`);
      this.ranks.set(pairKey(a, b), rank);
      const joined = new Uint8Array(this.bytes[a].length + this.bytes[b].length);
      joined.set(this.bytes[a]);
      joined.set(this.bytes[b], this.bytes[a].length);
      this.bytes.push(joined);
    });
  }

  get vocabSize(): number {
    return 256 + this.merges.length;
  }

  // Learns vocabSize - 256 merges from a corpus.
  static train(text: string, vocabSize: number): Tokenizer {
    if (vocabSize < 256 || vocabSize > 65536) throw new RangeError("vocabSize must be between 256 and 65536");
    // Work on unique pieces weighted by how often they occur: far fewer than the raw text.
    const counts = new Map<string, number>();
    for (const piece of text.match(PIECES) ?? []) counts.set(piece, (counts.get(piece) ?? 0) + 1);
    const words = [...counts].map(([piece, count]) => ({ ids: [...encoder.encode(piece)], count }));

    const merges: [number, number][] = [];
    while (256 + merges.length < vocabSize) {
      const pairs = new Map<number, number>();
      for (const { ids, count } of words) {
        for (let i = 0; i + 1 < ids.length; i++) {
          const key = pairKey(ids[i], ids[i + 1]);
          pairs.set(key, (pairs.get(key) ?? 0) + count);
        }
      }
      let best = -1;
      let bestCount = 0;
      for (const [key, count] of pairs) {
        // Ties go to the smaller pair, so training is deterministic.
        if (count > bestCount || (count === bestCount && key < best)) {
          best = key;
          bestCount = count;
        }
      }
      if (bestCount < 2) break; // Nothing left worth merging.
      const a = Math.floor(best / 65536);
      const b = best % 65536;
      const id = 256 + merges.length;
      merges.push([a, b]);
      for (const word of words) word.ids = mergePair(word.ids, a, b, id);
    }
    return new Tokenizer(merges);
  }

  encode(text: string): number[] {
    const out: number[] = [];
    for (const piece of text.match(PIECES) ?? []) {
      let ids = this.cache.get(piece);
      if (!ids) {
        ids = this.encodePiece(piece);
        if (this.cache.size < 100_000) this.cache.set(piece, ids);
      }
      for (const id of ids) out.push(id);
    }
    return out;
  }

  // Applies merges in the order they were learned, the lowest rank first.
  private encodePiece(piece: string): number[] {
    let ids = [...encoder.encode(piece)];
    while (ids.length > 1) {
      let bestRank = Infinity;
      for (let i = 0; i + 1 < ids.length; i++) {
        const rank = this.ranks.get(pairKey(ids[i], ids[i + 1]));
        if (rank !== undefined && rank < bestRank) bestRank = rank;
      }
      if (bestRank === Infinity) break;
      const [a, b] = this.merges[bestRank];
      ids = mergePair(ids, a, b, 256 + bestRank);
    }
    return ids;
  }

  // The bytes a token stands for. Useful for streaming output a token at a time.
  tokenBytes(id: number): Uint8Array {
    const bytes = this.bytes[id];
    if (!bytes) throw new RangeError(`unknown token ${id}`);
    return bytes;
  }

  decode(ids: readonly number[]): string {
    const parts = ids.map((id) => this.tokenBytes(id));
    const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
    let offset = 0;
    for (const part of parts) {
      out.set(part, offset);
      offset += part.length;
    }
    return new TextDecoder().decode(out);
  }
}

function mergePair(ids: number[], a: number, b: number, id: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
      out.push(id);
      i++;
    } else {
      out.push(ids[i]);
    }
  }
  return out;
}
