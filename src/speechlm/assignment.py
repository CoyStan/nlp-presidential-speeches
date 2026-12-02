"""Answer checks for notebooks/08_assignment.ipynb.

Numeric answers are recomputed from the data when checked, so they stay correct
if the corpus or the cleaning steps change. Multiple-choice answers are stored
as fingerprints (see :func:`speechlm.selfcheck.digest`).
"""

from __future__ import annotations

from functools import cached_property

from .data import keyword_in_context, load_speeches
from .ngrams import NGramModel
from .selfcheck import SelfCheck
from .tokens import tokenize

CHOICES = {"Q6": "5070534dcfad", "Q8": "75aedd10e022", "Q9": "9f247eab328b"}


class Assignment(SelfCheck):
    """One method per question. Each prints its result and records it for summary()."""

    @cached_property
    def speeches(self):
        return load_speeches()

    @cached_property
    def _tokens(self):
        return [tokenize(t) for t in self.speeches.transcript]

    @cached_property
    def _trigram(self):
        return NGramModel(3).fit(self._tokens)

    @cached_property
    def _modern_trigram(self):
        return NGramModel(3).fit([t for t, y in zip(self._tokens, self.speeches.year) if y >= 1945])

    # Part 1: the data
    def q1(self, answer):
        expected = int((self.speeches.president == "Lyndon B. Johnson").sum())
        self.number("Q1", answer, expected, tol=0,
                           hint="count rows where speeches.president == 'Lyndon B. Johnson'.")

    def q2(self, answer):
        words = self.speeches.transcript.str.split().str.len()
        expected = words[self.speeches.year < 1900].sum() / words.sum()
        self.number("Q2", answer, expected, tol=0.01,
                           hint="divide the words in speeches before 1900 by all words; answer as a decimal like 0.25.")

    # Part 2: probabilities
    def q3(self, answer):
        counts = self._trigram.next_word_counts("the federal")
        expected = counts["government"] / counts.sum()
        self.number("Q3", answer, expected, tol=0.002,
                           hint="count('the federal government') / count of everything after 'the federal'.")

    def q4(self, answer):
        expected = self._modern_trigram.next_word_probs("my fellow").index[0]
        self.text("Q4", answer, expected,
                         hint="fit the model only on speeches with year >= 1945, then look at next_word_probs('my fellow').")

    # Part 3: sampling
    def q5(self, answer):
        def test(runs):
            a, b = runs
            return list(a) == list(b) and len(a) == 15 and all(isinstance(w, str) for w in a)
        self.that("Q5", answer, test,
                         hint="generate 15 tokens twice with the same seed; put both lists in a tuple (run_a, run_b).")

    def q6(self, answer):
        self.choice("Q6", answer, CHOICES["Q6"], hint="re-read notebook 3, section 2.")

    # Part 4: memorization and sources
    def q7(self, president, year):
        hits = keyword_in_context(self.speeches, "the national debt is extinguished", limit=None)
        row = hits.iloc[0]
        self.text("Q7a", president, row.president, hint="use keyword_in_context(speeches, '...').")
        self.number("Q7b", year, row.date.year, tol=0, hint="the year of that speech, as a number.")

    def q8(self, answer):
        self.choice("Q8", answer, CHOICES["Q8"], hint="re-read notebook 4, section 3.")

    def q9(self, answer):
        self.choice("Q9", answer, CHOICES["Q9"], hint="re-read notebook 7, section 3.")

    # Part 5: written memo (structure only)
    def q10(self, memo):
        options = {"approve", "approve with conditions", "reject"}

        def test(m):
            return (
                str(m["recommendation"]).strip().lower() in options
                and len([r for r in m["risks"] if len(str(r).split()) >= 4]) >= 3
                and len([t for t in m["tests"] if len(str(t).split()) >= 4]) >= 2
                and len(str(m["human_oversight"]).split()) >= 25
            )
        self.complete(
            "Q10", memo, test,
            hint=("recommendation must be one of: approve / approve with conditions / reject; "
                  "give at least 3 risks and 2 tests (4+ words each) and a human_oversight paragraph of 25+ words."),
        )
