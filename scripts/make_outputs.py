"""Regenerate the CSV tables in outputs/ from the raw speeches.

    python scripts/make_outputs.py

Each file lists every word that followed a context in the corpus, with its
count and probability. They open directly in Excel or Google Sheets.
"""

from pathlib import Path

from speechlm import NGramModel, load_speeches, tokenize

OUT = Path(__file__).resolve().parents[1] / "outputs"

TABLES = {
    "bigram-public.csv": "public",
    "bigram-the.csv": "the",
    "trigram-the-public.csv": "the public",
    "trigram-my-public.csv": "my public",
}


def main() -> None:
    df = load_speeches()
    tokens = [tokenize(t) for t in df.transcript]
    models = {2: NGramModel(2).fit(tokens), 3: NGramModel(3).fit(tokens)}
    OUT.mkdir(exist_ok=True)
    for filename, context in TABLES.items():
        model = models[len(context.split()) + 1]
        counts = model.next_word_counts(context)
        table = counts.to_frame().assign(probability=(counts / counts.sum()).round(6))
        table.to_csv(OUT / filename)
        print(f"{filename:<26} {len(table):>6,} next words after {context!r}")


if __name__ == "__main__":
    main()
