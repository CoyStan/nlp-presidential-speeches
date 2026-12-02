"""N-gram language models: predict the next word by counting what came next before.

The idea fits in one line: P(next | context) = count(context + next) / count(context).

The notebooks build this by hand with ``collections.Counter`` first. This module
does the same counting, but stores n-grams as sorted NumPy integer keys so that
4.5 million tokens fit comfortably in memory and lookups stay fast.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .sampling import sample_from
from .tokens import UNK, Vocabulary, tokenize

BOS = "<s>"  # start-of-speech padding token
_BITS = 16  # each token ID gets 16 bits inside a uint64 key -> up to 65,535 types, n <= 4
_MAX_TYPES = 2**_BITS


def _keys(ids: np.ndarray, order: int) -> np.ndarray:
    """Pack each window of ``order`` consecutive IDs into one uint64 key."""
    n = len(ids) - order + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    key = np.zeros(n, dtype=np.uint64)
    for i in range(order):
        key = (key << np.uint64(_BITS)) | ids[i : i + n].astype(np.uint64)
    return key


class NGramModel:
    """A word-level n-gram model (n = 1 to 4) with optional add-k smoothing.

    Parameters
    ----------
    n : int
        How many words the model looks at: n=2 (bigram) uses one word of context,
        n=3 (trigram) uses two, and so on.
    min_count : int
        Words seen fewer times than this in training become ``<unk>``.
    """

    def __init__(self, n: int = 2, min_count: int = 1):
        if not 1 <= n <= 4:
            raise ValueError("n must be between 1 and 4")
        self.n = n
        self.min_count = min_count
        self.vocab: Vocabulary | None = None
        self._tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, token_lists: Iterable[Sequence[str]]) -> "NGramModel":
        """Count every n-gram (and every shorter one) in the training speeches."""
        token_lists = [list(t) for t in token_lists]
        self.vocab = Vocabulary(
            (t for toks in token_lists for t in toks), min_count=self.min_count
        )
        if BOS not in self.vocab:
            self.vocab.itos.append(BOS)
            self.vocab.stoi[BOS] = len(self.vocab.itos) - 1
        if len(self.vocab) >= _MAX_TYPES:
            raise ValueError("Vocabulary too large; raise min_count.")

        streams = [self._encode(toks) for toks in token_lists]
        bos = np.uint64(self.vocab.stoi[BOS])
        self._context_totals: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for order in range(1, self.n + 1):
            keys = np.concatenate([_keys(s, order) for s in streams])
            uniq, counts = np.unique(keys, return_counts=True)
            counts = counts.astype(np.int64)
            # The context of each n-gram is its key minus the last word; keeping
            # it sorted lets us find all continuations with a binary search.
            ctx = uniq >> np.uint64(_BITS)
            self._tables[order] = (uniq, counts, ctx)
            # Denominators: how many real next words followed each context
            # (padding tokens are never something the model predicts).
            real = (uniq & np.uint64(_MAX_TYPES - 1)) != bos
            if order == 1:
                self._unigram_total = int(counts[real].sum())
            else:
                ctx_uniq, inverse = np.unique(ctx[real], return_inverse=True)
                self._context_totals[order] = (ctx_uniq, np.bincount(inverse, weights=counts[real]))
        self.total_tokens = int(sum(len(s) - (self.n - 1) for s in streams))
        return self

    def _encode(self, tokens: Sequence[str]) -> np.ndarray:
        """Pad with start tokens and map words to IDs."""
        padded = [BOS] * (self.n - 1) + list(tokens)
        return np.array(self.vocab.encode(padded), dtype=np.int64)

    # ---------------------------------------------------------------- counting
    def _count_keys(self, order: int, keys: np.ndarray) -> np.ndarray:
        uniq, counts, _ = self._tables[order]
        idx = np.searchsorted(uniq, keys)
        idx_clipped = np.minimum(idx, len(uniq) - 1)
        found = uniq[idx_clipped] == keys
        return np.where(found, counts[idx_clipped], 0)

    def _lookup(self, ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return (next-word IDs, counts) for a context given as token IDs."""
        order = len(ids) + 1
        uniq, counts, ctx = self._tables[order]
        if ids:
            prefix = np.uint64(0)
            for i in ids:
                prefix = (prefix << np.uint64(_BITS)) | np.uint64(i)
            lo = int(np.searchsorted(ctx, prefix, side="left"))
            hi = int(np.searchsorted(ctx, prefix, side="right"))
        else:
            lo, hi = 0, len(uniq)
        next_ids = (uniq[lo:hi] & np.uint64(_MAX_TYPES - 1)).astype(np.int64)
        return next_ids, counts[lo:hi]

    def _context_ids(self, context: Sequence[str] | str) -> list[int]:
        if isinstance(context, str):
            context = tokenize(context)
        context = list(context)
        context = context[max(0, len(context) - (self.n - 1)):] if self.n > 1 else []
        return self.vocab.encode(context)

    def next_word_counts(self, context: Sequence[str] | str) -> pd.Series:
        """How often each word followed ``context`` in the training data.

        ``context`` can be a string ("the public") or a list of tokens. Only the
        last n-1 words are used: that is the model's entire memory.
        """
        next_ids, counts = self._lookup(self._context_ids(context))
        words = [self.vocab.itos[i] for i in next_ids]
        s = pd.Series(counts, index=pd.Index(words, name="next word"), name="count")
        return s.drop([BOS], errors="ignore").sort_values(ascending=False, kind="stable")

    def next_word_probs(self, context: Sequence[str] | str) -> pd.Series:
        """P(next word | context), estimated by relative frequency."""
        counts = self.next_word_counts(context)
        if counts.sum() == 0:
            return counts.astype(float).rename("probability")
        return (counts / counts.sum()).rename("probability")

    def has_seen(self, context: Sequence[str] | str) -> bool:
        """Did this exact context appear in training?"""
        return self.next_word_counts(context).sum() > 0

    # ------------------------------------------------------------- probability
    def _ngram_ids(self, tokens: Sequence[str]) -> np.ndarray:
        return self._encode(self.vocab.map_unknown(tokens))

    def log_probs(
        self, tokens: Sequence[str], k: float = 0.0, lambdas: Sequence[float] | None = None
    ) -> np.ndarray:
        """Natural-log probability the model assigns to each token in ``tokens``.

        ``k`` adds k to every count (add-k smoothing), so unseen combinations get
        a small probability instead of zero. ``lambdas`` (one weight per order,
        unigram first) blends the 1..n-gram estimates instead (interpolation).
        """
        ids = self._ngram_ids(tokens)
        V = len(self.vocab) - 1  # every token the model can predict (all but <s>)
        if lambdas is not None:
            if len(lambdas) != self.n or not np.isclose(sum(lambdas), 1):
                raise ValueError(f"lambdas needs {self.n} weights that sum to 1")
            p = np.zeros(len(ids) - (self.n - 1))
            for order, lam in enumerate(lambdas, start=1):
                p += lam * self._mle(ids, order, k=max(k, 1e-3) if order == 1 else 0.0, V=V)
            return np.log(p)
        p = self._mle(ids, self.n, k=k, V=V)
        with np.errstate(divide="ignore"):
            return np.log(p)

    def _mle(self, ids: np.ndarray, order: int, k: float, V: int) -> np.ndarray:
        """Smoothed relative frequency of each n-gram of ``order`` ending at each position."""
        offset = self.n - order
        sub = ids[offset:]
        num = self._count_keys(order, _keys(sub, order)).astype(float)
        if order == 1:
            den = np.full_like(num, self._unigram_total, dtype=float)
        else:
            ctx_uniq, totals = self._context_totals[order]
            ctx = _keys(sub[:-1], order - 1)
            idx = np.minimum(np.searchsorted(ctx_uniq, ctx), len(ctx_uniq) - 1)
            den = np.where(ctx_uniq[idx] == ctx, totals[idx], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (num + k) / (den + k * V)
        return np.nan_to_num(p, nan=0.0)

    def seen_fraction(self, token_lists: Iterable[Sequence[str]]) -> dict[str, float]:
        """Share of the n-grams (and of their contexts) in new text that appeared in training."""
        hit_ngram, hit_context, total = 0, 0, 0
        for toks in token_lists:
            ids = self._ngram_ids(toks)
            hit_ngram += int((self._count_keys(self.n, _keys(ids, self.n)) > 0).sum())
            if self.n > 1:
                ctx = _keys(ids[:-1], self.n - 1)
                hit_context += int((self._count_keys(self.n - 1, ctx) > 0).sum())
            total += len(ids) - self.n + 1
        return {"ngram": hit_ngram / total, "context": (hit_context / total) if self.n > 1 else 1.0}

    def perplexity(
        self, token_lists: Iterable[Sequence[str]], k: float = 0.0, lambdas: Sequence[float] | None = None
    ) -> float:
        """How "surprised" the model is by new text. Lower is better.

        A perplexity of 50 means the model is, on average, as unsure as if it were
        choosing uniformly among 50 words. Returns ``inf`` if any word gets zero
        probability (which happens with k=0 and unseen combinations).
        """
        lp = np.concatenate([self.log_probs(t, k=k, lambdas=lambdas) for t in token_lists])
        return float(np.exp(-lp.mean()))

    # --------------------------------------------------------------- generation
    def generate(
        self,
        prompt: Sequence[str] | str,
        max_tokens: int = 30,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int | None = None,
        stop_at: str | None = None,
    ) -> list[str]:
        """Continue ``prompt`` one word at a time by sampling from next-word probabilities.

        If the model has never seen the current context, it "backs off" to a
        shorter context (fewer words of memory) until it finds one it knows.
        """
        rng = np.random.default_rng(seed)
        tokens = tokenize(prompt) if isinstance(prompt, str) else list(prompt)
        out: list[str] = []
        for _ in range(max_tokens):
            history = ([BOS] * (self.n - 1) + tokens + out)[-(self.n - 1):] if self.n > 1 else []
            probs = None
            for start in range(len(history) + 1):
                probs = self._backoff_probs(history[start:])
                if probs is not None and len(probs):
                    break
            word = sample_from(probs, temperature=temperature, top_k=top_k, rng=rng)
            out.append(word)
            if stop_at is not None and word == stop_at:
                break
        return out

    def _backoff_probs(self, context: list[str]) -> pd.Series | None:
        next_ids, counts = self._lookup(self.vocab.encode(context))
        probs = pd.Series(counts, index=[self.vocab.itos[i] for i in next_ids], dtype=float)
        probs = probs.drop([UNK, BOS], errors="ignore")
        return probs / probs.sum() if probs.sum() > 0 else None
