"""Turning text into tokens, and tokens into numbers.

Everything here is deliberately small enough to read in one sitting.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# A word is letters/digits, optionally joined by an apostrophe or hyphen
# ("nation's", "self-government"). Common punctuation becomes its own token.
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*|[.,;:!?]")
PUNCTUATION = set(".,;:!?")
UNK = "<unk>"

_NORMALIZE = str.maketrans({"’": "'", "‘": "'", "—": " ", "–": "-"})


def tokenize(text: str, keep_punctuation: bool = True) -> list[str]:
    """Split text into lowercase word and punctuation tokens.

    >>> tokenize("My fellow Americans, the Nation's work is not done.")
    ['my', 'fellow', 'americans', ',', 'the', "nation's", 'work', 'is', 'not', 'done', '.']
    """
    tokens = TOKEN_PATTERN.findall(text.lower().translate(_NORMALIZE))
    if not keep_punctuation:
        tokens = [t for t in tokens if t not in PUNCTUATION]
    return tokens


def detokenize(tokens: Iterable[str]) -> str:
    """Join tokens back into readable text (no space before punctuation)."""
    out = ""
    for tok in tokens:
        if tok in PUNCTUATION or not out:
            out += tok
        else:
            out += " " + tok
    return out


class Vocabulary:
    """A two-way lookup between tokens and integer IDs.

    Models only ever see the IDs. Words outside the vocabulary map to ``<unk>``.
    """

    def __init__(self, tokens: Iterable[str], max_size: int | None = None, min_count: int = 1):
        counts = Counter(tokens)
        kept = [t for t, c in counts.most_common(max_size) if c >= min_count and t != UNK]
        self.itos: list[str] = [UNK, *kept]
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.counts = counts

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.stoi.get(t, 0) for t in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.itos[i] for i in ids]

    def map_unknown(self, tokens: Iterable[str]) -> list[str]:
        """Replace out-of-vocabulary tokens with ``<unk>``."""
        return [t if t in self.stoi else UNK for t in tokens]


# ---------------------------------------------------------------------------
# Byte-pair encoding (BPE): how GPT-style models build sub-word tokens
# ---------------------------------------------------------------------------

END_OF_WORD = "</w>"


def train_bpe(word_counts: Counter, num_merges: int = 200) -> list[tuple[str, str]]:
    """Learn BPE merges from a word-frequency table.

    Start with every word spelled as characters, then repeatedly glue together
    the most frequent adjacent pair. Returns the merges in the order learned.
    """
    vocab = {tuple(word) + (END_OF_WORD,): c for word, c in word_counts.items()}
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter = Counter()
        for symbols, count in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[a, b] += count
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        vocab = {_merge(symbols, best): c for symbols, c in vocab.items()}
    return merges


def _merge(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def bpe_encode(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Split one word into sub-word pieces using learned merges."""
    symbols = tuple(word) + (END_OF_WORD,)
    for pair in merges:
        symbols = _merge(symbols, pair)
    pieces = [s.replace(END_OF_WORD, "") for s in symbols]
    return [p for p in pieces if p]
