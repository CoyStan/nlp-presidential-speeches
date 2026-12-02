"""Export the data files used by the web explorer in docs/.

    python scripts/build_explorer_data.py

Writes to docs/data/:

- ngrams-all.json, ngrams-1789-1899.json, ngrams-1945-2023.json
  Compact bigram/trigram tables, one per era. Words are stored as indices into
  a vocabulary list; each context keeps its total count and top next words.
- tokenizer.json
  Byte-pair-encoding merges learned from the speeches, plus the 8,000-word
  vocabulary of a word-level model, for the tokenizer demo.

The attention viewer's data comes from scripts/build_attention_data.py.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from speechlm import NGramModel, load_speeches, tokenize
from speechlm.tokens import train_bpe

OUT = Path(__file__).resolve().parents[1] / "docs" / "data"
VOCAB_SIZE = 6_000
TOP_BIGRAM = 15
TOP_TRIGRAM = 12
MIN_TRIGRAM_CONTEXT = 12
BPE_WORDS = 8_000
BPE_MERGES = 2_000
WORD_VOCAB = 8_000

ERAS = {
    "all": ("All speeches", lambda df: df),
    "1789-1899": ("1789-1899", lambda df: df[df.year < 1900]),
    "1945-2023": ("1945-2023", lambda df: df[df.year >= 1945]),
}


def export_ngrams(key: str, label: str, speeches: pd.DataFrame) -> None:
    token_lists = [tokenize(t) for t in speeches.transcript]
    freq = Counter(t for toks in token_lists for t in toks)
    vocab = [w for w, _ in freq.most_common(VOCAB_SIZE)]
    index = {w: i for i, w in enumerate(vocab)}
    bigram = NGramModel(2).fit(token_lists)
    trigram = NGramModel(3).fit(token_lists)

    def pack(counts, top):
        kept = [(index[w], int(c)) for w, c in counts.items() if w in index][:top]
        return [int(counts.sum()), [x for pair in kept for x in pair]]

    bi = {}
    for w in vocab:
        counts = bigram.next_word_counts([w])
        if counts.sum():
            bi[index[w]] = pack(counts, TOP_BIGRAM)

    pairs = Counter(p for toks in token_lists for p in zip(toks, toks[1:]))
    tri = {
        f"{index[a]},{index[b]}": pack(trigram.next_word_counts([a, b]), TOP_TRIGRAM)
        for (a, b), c in pairs.items()
        if c >= MIN_TRIGRAM_CONTEXT and a in index and b in index
    }
    data = {
        "era": key,
        "label": label,
        "speeches": len(speeches),
        "tokens": int(sum(map(len, token_lists))),
        "first": str(speeches.date.min().date()),
        "last": str(speeches.date.max().date()),
        "vocab": vocab,
        "bi": bi,
        "tri": tri,
    }
    path = OUT / f"ngrams-{key}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{path.name:<24} {path.stat().st_size / 1e6:4.1f} MB  {len(speeches):>5} speeches, "
          f"{len(tri):,} two-word contexts")


def export_tokenizer(speeches: pd.DataFrame) -> None:
    freq = Counter(t for s in speeches.transcript for t in tokenize(s, keep_punctuation=False))
    alpha = Counter({w: c for w, c in freq.items() if w.isalpha()})
    merges = train_bpe(Counter(dict(alpha.most_common(BPE_WORDS))), num_merges=BPE_MERGES)
    data = {
        "merges": [f"{a} {b}" for a, b in merges],
        "end_of_word": "</w>",
        "word_vocab": [w for w, _ in freq.most_common(WORD_VOCAB)],
        "trained_on": f"the {BPE_WORDS:,} most common words in the speeches",
    }
    path = OUT / "tokenizer.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{path.name:<24} {path.stat().st_size / 1e6:4.1f} MB  {len(merges):,} merges")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    speeches = load_speeches()
    for key, (label, select) in ERAS.items():
        export_ngrams(key, label, select(speeches))
    export_tokenizer(speeches)


if __name__ == "__main__":
    main()
