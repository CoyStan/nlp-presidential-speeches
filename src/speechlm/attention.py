"""Attention in plain NumPy, small enough to compute by hand.

Each word asks a question (query), every earlier word advertises what it offers
(key), and the answer is a weighted blend of what those words carry (values).
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Turn any list of scores into positive weights that sum to 1."""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n: int) -> np.ndarray:
    """True where a word may look: itself and earlier words, never the future."""
    return np.tril(np.ones((n, n), dtype=bool))


def attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product attention.

    Returns ``(output, weights)``. ``weights[i, j]`` is how much word i draws on
    word j; each row sums to 1.
    """
    d = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d)
    if causal:
        scores = np.where(causal_mask(len(Q)), scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights
