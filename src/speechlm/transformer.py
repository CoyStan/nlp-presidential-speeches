"""A tiny GPT-style transformer, small enough to train on a laptop CPU.

It has every part a production LLM has (token embeddings, position embeddings,
masked self-attention, feed-forward layers, residual connections, layer norm,
and a softmax over the vocabulary) at about 1/100,000th of the scale.

Requires PyTorch (preinstalled on Google Colab): ``pip install torch``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokens import Vocabulary


@dataclass
class Config:
    vocab_size: int
    context: int = 32  # how many tokens the model can see at once
    d_model: int = 128  # length of each token's vector
    n_heads: int = 4  # attention heads per layer
    n_layers: int = 2  # transformer blocks stacked
    dropout: float = 0.1


class SelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.context, cfg.context, dtype=torch.bool))
        self.register_buffer("mask", mask)
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, C/heads)
        q, k, v = (t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # no peeking ahead
        weights = F.softmax(scores, dim=-1)
        self.last_weights = weights.detach()
        out = (self.drop(weights) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # words exchange information
        x = x + self.mlp(self.ln2(x))  # each word "thinks" on its own
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # share input/output embeddings
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Small random starting weights (as in GPT-2), so the untrained model
        # spreads its bets evenly across the vocabulary.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))  # a score for every word in the vocabulary

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def attention_maps(self) -> list[np.ndarray]:
        """Attention weights from the last forward pass: one (heads, T, T) array per layer."""
        return [b.attn.last_weights[0].cpu().numpy() for b in self.blocks]

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def make_batches(ids: np.ndarray, context: int, batch_size: int, rng: np.random.Generator):
    starts = rng.integers(0, len(ids) - context, size=batch_size)  # last start still has a target
    x = np.stack([ids[s : s + context] for s in starts])
    y = np.stack([ids[s + 1 : s + context + 1] for s in starts])
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


@torch.no_grad()
def evaluate(model: TinyGPT, ids: np.ndarray, n_batches: int = 20, batch_size: int = 64, seed: int = 0) -> float:
    """Average next-token cross-entropy (in nats) on held-out text."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = make_batches(ids, model.cfg.context, batch_size, rng)
        x, y = x.to(model.device), y.to(model.device)
        logits = model(x)
        losses.append(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item())
    model.train(was_training)
    return float(np.mean(losses))


def pick_device() -> torch.device:
    """Use a GPU if one is available (e.g. Colab: Runtime > Change runtime type > GPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save(model: TinyGPT, vocab: Vocabulary, path, history: list[dict] | None = None) -> None:
    """Save weights, settings and vocabulary together in one file."""
    torch.save({"config": model.cfg.__dict__, "state": model.state_dict(),
                "itos": vocab.itos, "history": history or []}, path)


def load(path) -> tuple[TinyGPT, Vocabulary, list[dict]]:
    """Load a model saved with :func:`save`. Returns (model, vocab, training history)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyGPT(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    vocab = Vocabulary([])
    vocab.itos = list(ckpt["itos"])
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    return model, vocab, ckpt["history"]


def train(
    model: TinyGPT,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    steps: int = 1500,
    batch_size: int = 32,
    lr: float = 3e-3,
    eval_every: int = 250,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict]:
    """Train with AdamW; returns a log of train/validation perplexity."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    history, start = [], time.time()
    for step in range(1, steps + 1):
        x, y = make_batches(train_ids, model.cfg.context, batch_size, rng)
        x, y = x.to(model.device), y.to(model.device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            row = {
                "step": step,
                "train_perplexity": math.exp(evaluate(model, train_ids)),
                "val_perplexity": math.exp(evaluate(model, val_ids)),
                "seconds": round(time.time() - start, 1),
            }
            history.append(row)
            if verbose:
                print(
                    f"step {step:>5}  train ppl {row['train_perplexity']:7.1f}  "
                    f"val ppl {row['val_perplexity']:7.1f}  ({row['seconds']}s)"
                )
    model.eval()
    return history


@torch.no_grad()
def next_token_probs(model: TinyGPT, vocab: Vocabulary, tokens: Sequence[str], top: int = 10):
    """The model's probability for each possible next word, as a pandas Series."""
    import pandas as pd

    ids = torch.tensor([vocab.encode(tokens)[-model.cfg.context :]], device=model.device)
    probs = F.softmax(model(ids)[0, -1], dim=-1).cpu().numpy()
    order = np.argsort(-probs)[:top]
    return pd.Series(probs[order], index=[vocab.itos[i] for i in order], name="probability")


@torch.no_grad()
def generate(
    model: TinyGPT,
    vocab: Vocabulary,
    prompt: Sequence[str],
    max_tokens: int = 30,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = None,
) -> list[str]:
    """Continue a prompt, one sampled token at a time."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    ids = vocab.encode(prompt)
    for _ in range(max_tokens):
        x = torch.tensor([ids[-model.cfg.context :]], device=model.device)
        logits = model(x)[0, -1].cpu()
        logits[0] = float("-inf")  # never emit <unk>
        if temperature == 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / temperature
            if top_k:
                cutoff = torch.topk(logits, top_k).values[-1]
                logits[logits < cutoff] = float("-inf")
            nxt = int(torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen))
        ids.append(nxt)
    return vocab.decode(ids[len(vocab.encode(prompt)) :])
