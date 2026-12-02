"""Export compact bigram/trigram tables for the web explorer in docs/.

    python scripts/build_explorer_data.py

Writes docs/data/ngrams.json. Words are stored as indices into a vocabulary
list; each context keeps its total count and its most frequent next words.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from speechlm import NGramModel, load_speeches, tokenize

OUT = Path(__file__).resolve().parents[1] / "docs" / "data" / "ngrams.json"
VOCAB_SIZE = 6_000
TOP_BIGRAM = 15
TOP_TRIGRAM = 12
MIN_TRIGRAM_CONTEXT = 15


def main() -> None:
    speeches = load_speeches()
    token_lists = [tokenize(t) for t in speeches.transcript]
    freq = Counter(t for toks in token_lists for t in toks)
    vocab = [w for w, _ in freq.most_common(VOCAB_SIZE)]
    index = {w: i for i, w in enumerate(vocab)}

    bigram = NGramModel(2).fit(token_lists)
    trigram = NGramModel(3).fit(token_lists)

    def pack(counts, top):
        total = int(counts.sum())
        kept = [(index[w], int(c)) for w, c in counts.items() if w in index][:top]
        return [total, [x for pair in kept for x in pair]]

    bi = {}
    for w in vocab:
        counts = bigram.next_word_counts([w])
        if counts.sum():
            bi[index[w]] = pack(counts, TOP_BIGRAM)

    pair_counts = Counter()
    for toks in token_lists:
        pair_counts.update(zip(toks, toks[1:]))
    tri = {}
    for (a, b), c in pair_counts.items():
        if c >= MIN_TRIGRAM_CONTEXT and a in index and b in index:
            tri[f"{index[a]},{index[b]}"] = pack(trigram.next_word_counts([a, b]), TOP_TRIGRAM)

    data = {
        "source": "Miller Center, University of Virginia: Presidential Speeches (data.millercenter.org)",
        "speeches": len(speeches),
        "tokens": int(sum(map(len, token_lists))),
        "first": str(speeches.date.min().date()),
        "last": str(speeches.date.max().date()),
        "vocab": vocab,
        "unigram": [int(freq[w]) for w in vocab],
        "bi": bi,
        "tri": tri,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{OUT.relative_to(OUT.parents[2])}: {OUT.stat().st_size / 1e6:.1f} MB, "
          f"{len(bi):,} one-word contexts, {len(tri):,} two-word contexts")


if __name__ == "__main__":
    main()
