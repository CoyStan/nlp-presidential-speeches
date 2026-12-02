"""Train the tiny transformer used in notebook 06 and save it to models/.

    python scripts/train_transformer.py                 # defaults used for the shipped checkpoint
    python scripts/train_transformer.py --steps 500     # quick run

The train/validation split, vocabulary and model size match notebook 06, so the
saved checkpoint can be compared directly with the n-gram baselines there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from speechlm import load_speeches, tokenize
from speechlm import transformer as tf
from speechlm.tokens import Vocabulary

ROOT = Path(__file__).resolve().parents[1]


def split_ids(seed: int = 0, vocab_size: int = 8_000):
    """90/10 split by speech (same as notebooks 04 and 06), then map tokens to IDs."""
    speeches = load_speeches()
    token_lists = [tokenize(t) for t in speeches.transcript]
    order = np.random.default_rng(seed).permutation(len(token_lists))
    cut = int(0.9 * len(order))
    train = [token_lists[i] for i in order[:cut]]
    val = [token_lists[i] for i in order[cut:]]
    vocab = Vocabulary((t for toks in train for t in toks), max_size=vocab_size)
    flat = lambda lists: np.array(vocab.encode([t for toks in lists for t in toks]), dtype=np.int64)
    return vocab, flat(train), flat(val), train, val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--context", type=int, default=48)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (more is often slower)")
    ap.add_argument("--out", default=str(ROOT / "models" / "tiny-gpt-speeches.pt"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    vocab, train_ids, val_ids, _, _ = split_ids()
    model = tf.TinyGPT(tf.Config(vocab_size=len(vocab), context=args.context)).to(tf.pick_device())
    print(f"{model.n_params():,} parameters on {model.device}; {len(train_ids):,} training tokens")
    history = tf.train(model, train_ids, val_ids, steps=args.steps, batch_size=args.batch_size,
                       lr=args.lr, eval_every=max(1, args.steps // 12))
    Path(args.out).parent.mkdir(exist_ok=True)
    tf.save(model.cpu(), vocab, args.out, history)
    print(json.dumps(history[-1]), "->", args.out)


if __name__ == "__main__":
    main()
