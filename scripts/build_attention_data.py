"""Export attention weights and predictions from the tiny GPT for the web explorer.

    python scripts/build_attention_data.py

Runs models/tiny-gpt-speeches.pt over short passages from real speeches and
writes docs/data/attention.json with, for each passage:

- the tokens, and which of them are <unk> to the model
- attention weights for every layer and head (rows = tokens, causal)
- the model's top predictions after each token, and the probability it gave
  to the word that actually came next
- whether the speech was in the model's training data
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from speechlm import load_speeches, tokenize
from speechlm import transformer as tf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "attention.json"

# (date, a phrase inside the passage, label). Each passage starts at the
# beginning of the sentence containing the phrase.
PASSAGES = [
    ("1933-03-04", "the only thing we have to fear", "Franklin D. Roosevelt, First Inaugural"),
    ("1961-01-20", "ask not what your country", "John F. Kennedy, Inaugural Address"),
    ("1961-01-17", "military-industrial complex", "Dwight D. Eisenhower, Farewell Address"),
    ("1917-04-02", "made safe for democracy", "Woodrow Wilson, War Message to Congress"),
    ("1796-09-19", "observe good faith and justice", "George Washington, Farewell Address"),
    ("1987-06-12", "tear down this wall", "Ronald Reagan, Brandenburg Gate"),
    ("1833-12-03", "the national debt is extinguished", "Andrew Jackson, Fifth Annual Message"),
]
MAX_TOKENS = 36
LEAD = 14  # how many tokens before the phrase a passage may start


def find_passage(text: str, phrase: str) -> list[str]:
    """About MAX_TOKENS tokens around ``phrase``, starting at a sentence break if one is close."""
    m = re.search(re.escape(phrase), text, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"phrase not found: {phrase!r}")
    before = tokenize(text[max(0, m.start() - 600): m.start()])
    after = tokenize(text[m.start():])
    lead = before[-LEAD:]
    breaks = [i for i, t in enumerate(lead) if t in {".", "!", "?"}]
    if breaks:
        lead = lead[breaks[-1] + 1:]
    return (lead + after)[:MAX_TOKENS]


def main() -> None:
    model, vocab, _ = tf.load(ROOT / "models" / "tiny-gpt-speeches.pt")
    speeches = load_speeches()
    order = np.random.default_rng(0).permutation(len(speeches))  # same split as training
    train_rows = set(order[: int(0.9 * len(order))].tolist())

    passages = []
    for date, phrase, label in PASSAGES:
        rows = speeches.index[(speeches.date == date) & speeches.transcript.str.contains(phrase, case=False, regex=False)]
        if len(rows) == 0:
            raise ValueError(f"no speech on {date} contains {phrase!r}")
        row = int(rows[0])
        rec = speeches.loc[row]
        tokens = find_passage(rec.transcript, phrase)
        ids = vocab.encode(tokens)
        with torch.no_grad():
            logits = model(torch.tensor([ids]))[0]
        probs = F.softmax(logits, dim=-1).numpy()
        maps = model.attention_maps()  # one (heads, T, T) array per layer

        preds, actual = [], []
        for t in range(len(tokens)):
            top = np.argsort(-probs[t])[:5]
            preds.append([[vocab.itos[i], round(float(probs[t, i]), 4)] for i in top])
            actual.append(round(float(probs[t, ids[t + 1]]), 4) if t + 1 < len(ids) else None)

        passages.append({
            "label": label,
            "president": rec.president,
            "date": date,
            "title": rec.title,
            "url": rec.url,
            "seen_in_training": row in train_rows,
            "tokens": tokens,
            "unknown": [i == 0 for i in ids],
            # attention[layer][head][row] lists weights for tokens 0..row
            "attention": [[[[round(float(x), 3) for x in m[h, r, : r + 1]] for r in range(len(tokens))]
                           for h in range(m.shape[0])] for m in maps],
            "predictions": preds,
            "p_actual_next": actual,
        })
        seen = "seen" if row in train_rows else "UNSEEN"
        print(f"{label:<42} {len(tokens):>2} tokens  ({seen} in training)")

    data = {
        "model": {"parameters": model.n_params(), "layers": len(model.blocks),
                  "heads": model.cfg.n_heads, "context": model.cfg.context, "vocab": len(vocab)},
        "passages": passages,
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
