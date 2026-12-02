"""Word embeddings: describe each word by the company it keeps.

Recipe (no neural network required):

1. Count how often each pair of words appears within a few words of each other.
2. Turn raw counts into PPMI scores ("did these words co-occur more than chance?").
3. Compress each word's long row of scores into ~100 numbers with SVD.

Words used in similar contexts end up with similar vectors. Neural models such
as word2vec and the embedding layer of an LLM learn vectors with the same goal.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from .tokens import PUNCTUATION


def cooccurrence_matrix(
    token_lists: Iterable[Sequence[str]], vocab: Sequence[str], window: int = 4
) -> sparse.csr_matrix:
    """Count how often word j appears within ``window`` words of word i."""
    index = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    total = sparse.csr_matrix((V, V), dtype=np.float64)
    for d in range(1, window + 1):
        rows, cols = [], []
        for toks in token_lists:
            ids = np.array([index.get(t, -1) for t in toks if t not in PUNCTUATION])
            a, b = ids[:-d], ids[d:]
            ok = (a >= 0) & (b >= 0)
            rows.append(a[ok])
            cols.append(b[ok])
        r, c = np.concatenate(rows), np.concatenate(cols)
        m = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(V, V)).tocsr()
        total = total + m + m.T  # count both directions
    return total


def ppmi(counts: sparse.csr_matrix, alpha: float = 0.75) -> sparse.csr_matrix:
    """Positive pointwise mutual information.

    PMI(i, j) = log( P(i, j) / (P(i) P(j)) ). Positive means "more often together
    than chance". Negative values are clipped to zero. ``alpha`` < 1 slightly
    boosts rare context words, a standard trick from word2vec.
    """
    counts = counts.tocoo()
    total = counts.sum()
    row = np.asarray(counts.sum(axis=1)).ravel()
    col = np.asarray(counts.sum(axis=0)).ravel() ** alpha
    col_total = col.sum()
    p_ij = counts.data / total
    p_i = row[counts.row] / total
    p_j = col[counts.col] / col_total
    pmi = np.log(p_ij / (p_i * p_j))
    keep = pmi > 0
    return sparse.csr_matrix(
        (pmi[keep], (counts.row[keep], counts.col[keep])), shape=counts.shape
    )


class WordVectors:
    """A table of word vectors with similarity lookups."""

    def __init__(self, words: Sequence[str], vectors: np.ndarray):
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.where(norms == 0, 1, norms)

    @classmethod
    def fit(
        cls,
        token_lists: Iterable[Sequence[str]],
        vocab_size: int = 10_000,
        dim: int = 100,
        window: int = 4,
        seed: int = 0,
    ) -> "WordVectors":
        """Build vectors for the ``vocab_size`` most frequent words."""
        token_lists = list(token_lists)
        from collections import Counter

        freq = Counter(t for toks in token_lists for t in toks if t not in PUNCTUATION)
        vocab = [w for w, _ in freq.most_common(vocab_size)]
        m = ppmi(cooccurrence_matrix(token_lists, vocab, window=window))
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(min(m.shape))
        u, s, _ = svds(m, k=dim, v0=v0)
        order = np.argsort(-s)
        return cls(vocab, u[:, order] * np.sqrt(s[order]))

    def __contains__(self, word: str) -> bool:
        return word in self.index

    def __getitem__(self, word: str) -> np.ndarray:
        return self.vectors[self.index[word]]

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity: 1 = same direction, 0 = unrelated."""
        return float(self[a] @ self[b])

    def most_similar(self, word: str | np.ndarray, k: int = 10, exclude: Sequence[str] = ()) -> pd.Series:
        """The ``k`` words whose vectors point most nearly the same way."""
        vec = self[word] if isinstance(word, str) else word / np.linalg.norm(word)
        sims = self.vectors @ vec
        skip = set(exclude) | ({word} if isinstance(word, str) else set())
        order = [i for i in np.argsort(-sims) if self.words[i] not in skip][:k]
        return pd.Series(sims[order], index=[self.words[i] for i in order], name="similarity")

    def analogy(self, a: str, b: str, c: str, k: int = 5) -> pd.Series:
        """a is to b as c is to ?  (computed as b - a + c)."""
        return self.most_similar(self[b] - self[a] + self[c], k=k, exclude=[a, b, c])
