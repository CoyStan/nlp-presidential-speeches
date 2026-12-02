"""Choosing the next word: greedy picks, temperature, and top-k.

Every language model, from a bigram table to a frontier LLM, ends each step with
a probability distribution over possible next tokens. These functions decide
which one actually gets written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_temperature(probs: pd.Series, temperature: float) -> pd.Series:
    """Sharpen (T < 1) or flatten (T > 1) a probability distribution.

    Mathematically: raise each probability to the power 1/T, then renormalize.
    T -> 0 always picks the single most likely word ("greedy"); T = 1 leaves the
    distribution unchanged; large T approaches a uniform random choice.
    """
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    probs = probs[probs > 0]
    if temperature == 0:
        out = pd.Series(0.0, index=probs.index)
        out[probs.idxmax()] = 1.0
        return out
    logp = np.log(probs.to_numpy()) / temperature
    logp -= logp.max()  # numerical stability
    w = np.exp(logp)
    return pd.Series(w / w.sum(), index=probs.index, name=probs.name)


def apply_top_k(probs: pd.Series, k: int | None) -> pd.Series:
    """Keep only the k most likely words, then renormalize. k=None or 0 keeps all."""
    if not k or k >= len(probs):
        return probs
    top = probs.nlargest(k)
    return top / top.sum()


def sample_from(
    probs: pd.Series,
    temperature: float = 1.0,
    top_k: int | None = None,
    rng: np.random.Generator | None = None,
) -> str:
    """Draw one word from a distribution after applying temperature and top-k."""
    rng = rng or np.random.default_rng()
    p = apply_top_k(apply_temperature(probs, temperature), top_k)
    return str(rng.choice(p.index.to_numpy(), p=p.to_numpy()))
