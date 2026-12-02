"""Load the Miller Center presidential speeches corpus.

The raw file lives at ``data/presidential-speeches.json``: a list of records with
``title``, ``date``, ``url``, ``president`` and ``transcript`` fields.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

DATA_FILENAME = "presidential-speeches.json"
MILLER_CENTER = "https://millercenter.org"


def find_data_file(start: str | Path | None = None) -> Path:
    """Find ``data/presidential-speeches.json`` by walking up from ``start``.

    This lets the same code run from the repo root, from ``notebooks/``, or from
    a Colab checkout without anyone editing file paths.
    """
    here = Path(start or Path.cwd()).resolve()
    package_root = Path(__file__).resolve().parents[2]
    for folder in [here, *here.parents, package_root]:
        candidate = folder / "data" / DATA_FILENAME
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find data/{DATA_FILENAME}. Run from inside the repository, "
        "or pass the path explicitly: load_speeches('path/to/file.json')."
    )


def load_speeches(path: str | Path | None = None, dedupe: bool = True) -> pd.DataFrame:
    """Return the corpus as a DataFrame sorted by date.

    Columns: ``date``, ``year``, ``president``, ``title``, ``url``, ``transcript``,
    ``n_chars``.

    Transcripts are cleaned of leftover HTML codes: 223 speeches contain text
    such as ``nation&#39;s`` or ``&mdash;``, which become ``nation's`` and a dash.

    With ``dedupe=True`` (the default), speeches that share a title and date are
    collapsed to the longest version. The raw file has 7 such pairs (e.g. two
    copies of Benjamin Harrison's annual messages with slightly different text).
    """
    path = Path(path) if path else find_data_file()
    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    df["transcript"] = df["transcript"].map(html.unescape)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["url"] = MILLER_CENTER + df["url"]
    df["n_chars"] = df["transcript"].str.len()

    if dedupe:
        df = (
            df.sort_values("n_chars", ascending=False)
            .drop_duplicates(subset=["title", "date"], keep="first")
        )

    cols = ["date", "year", "president", "title", "url", "transcript", "n_chars"]
    return df.sort_values("date").reset_index(drop=True)[cols]


def president_order(df: pd.DataFrame) -> list[str]:
    """Presidents ordered by the date of their first speech in the corpus."""
    return df.groupby("president")["date"].min().sort_values().index.tolist()


def keyword_in_context(
    df: pd.DataFrame, phrase: str, width: int = 60, limit: int | None = 10, seed: int | None = 0
) -> pd.DataFrame:
    """Find every place a phrase appears, with the text around it and a source link.

    This is the oldest tool in text analysis (a "concordance"). It answers the
    question a model cannot: *where* did this pattern come from?
    """
    pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
    rows = []
    for rec in df.itertuples():
        for m in pattern.finditer(rec.transcript):
            left = rec.transcript[max(0, m.start() - width): m.start()]
            right = rec.transcript[m.end(): m.end() + width]
            rows.append({
                "date": rec.date.date(), "president": rec.president,
                "left": " ".join(left.split()), "match": m.group(0),
                "right": " ".join(right.split()), "url": rec.url,
            })
    out = pd.DataFrame(rows, columns=["date", "president", "left", "match", "right", "url"])
    if limit is not None and len(out) > limit:
        out = out.sample(limit, random_state=seed).sort_values("date")
    return out.reset_index(drop=True)
