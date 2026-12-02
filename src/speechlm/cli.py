"""Command-line playground.

    speechlm next "the public"                    # what word comes next?
    speechlm generate "my fellow citizens" -t 0.8  # let the model write
    speechlm generate "we must" -s 3 --seed 7      # three samples, reproducible
"""

from __future__ import annotations

import argparse

from .data import load_speeches
from .ngrams import NGramModel
from .tokens import detokenize, tokenize


def _model(n: int) -> NGramModel:
    df = load_speeches()
    return NGramModel(n).fit(tokenize(t) for t in df.transcript)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="speechlm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_next = sub.add_parser("next", help="show the most likely next words")
    p_next.add_argument("context")
    p_next.add_argument("--n", type=int, default=3, help="n-gram size (2-4), default 3")
    p_next.add_argument("--top", type=int, default=10)

    p_gen = sub.add_parser("generate", help="continue a prompt")
    p_gen.add_argument("prompt")
    p_gen.add_argument("--n", type=int, default=3, help="n-gram size (2-4), default 3")
    p_gen.add_argument("-t", "--temperature", type=float, default=1.0)
    p_gen.add_argument("-k", "--top-k", type=int, default=None)
    p_gen.add_argument("-l", "--length", type=int, default=40)
    p_gen.add_argument("-s", "--samples", type=int, default=1, dest="samples")
    p_gen.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(argv)
    model = _model(args.n)

    if args.cmd == "next":
        probs = model.next_word_probs(tokenize(args.context))
        if probs.empty:
            print(f"The {args.n}-gram model never saw {args.context!r} in the speeches.")
            return
        for word, p in probs.head(args.top).items():
            print(f"{p:7.1%}  {'#' * round(p * 50):<50}  {word}")
    else:
        for i in range(args.samples):
            seed = None if args.seed is None else args.seed + i
            prompt = tokenize(args.prompt)
            words = model.generate(prompt, args.length, temperature=args.temperature,
                                   top_k=args.top_k, seed=seed)
            print(detokenize(prompt + words), "\n")


if __name__ == "__main__":
    main()
