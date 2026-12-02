"""Self-checks for the graded assignment notebook.

Each check prints one line:

    ✓ Q3 correct
    … Q4 not answered yet
    ✗ Q5 not yet: <hint>      (raises AssertionError so the cell turns red)

Unanswered questions (``None``) never fail, so the blank assignment runs top
to bottom. Multiple-choice answers are compared by a salted hash, so the
answer key is not printed in the notebook.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable


def digest(question: str, answer: Any) -> str:
    """Short fingerprint of an answer. Instructors use this to write new questions."""
    text = f"speechlm:{question}:{str(answer).strip().lower()}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class SelfCheck:
    """Collects results so the last cell can print a scoreboard."""

    def __init__(self) -> None:
        self.results: dict[str, str] = {}

    # -- internal -----------------------------------------------------------
    def _record(self, question: str, ok: bool | None, hint: str) -> bool:
        if ok is None:
            self.results[question] = "not answered"
            print(f"… {question} not answered yet")
            return False
        self.results[question] = "correct" if ok else "not yet"
        if ok:
            print(f"✓ {question} correct")
            return True
        raise AssertionError(f"✗ {question} not yet: {hint}")

    # -- check types ----------------------------------------------------------
    def number(self, question: str, answer: Any, expected: float, tol: float = 1e-3, hint: str = "") -> bool:
        """A number, within an absolute tolerance."""
        if answer is None:
            return self._record(question, None, hint)
        try:
            ok = math.isclose(float(answer), float(expected), abs_tol=tol)
        except (TypeError, ValueError):
            return self._record(question, False, "the answer should be a number. " + hint)
        return self._record(question, ok, hint)

    def text(self, question: str, answer: Any, expected: str, hint: str = "") -> bool:
        """A word or short phrase, ignoring case and surrounding spaces."""
        if answer is None:
            return self._record(question, None, hint)
        return self._record(question, str(answer).strip().lower() == str(expected).strip().lower(), hint)

    def choice(self, question: str, answer: Any, expected_digest: str, hint: str = "") -> bool:
        """A multiple-choice letter, checked against :func:`digest`."""
        if answer is None:
            return self._record(question, None, hint)
        return self._record(question, digest(question, answer) == expected_digest, hint)

    def that(self, question: str, answer: Any, test: Callable[[Any], bool], hint: str = "") -> bool:
        """Any custom test, e.g. "two runs with the same seed are identical"."""
        if answer is None:
            return self._record(question, None, hint)
        try:
            ok = bool(test(answer))
        except Exception:  # a malformed answer is "not yet", with the hint
            ok = False
        return self._record(question, ok, hint)

    def complete(self, question: str, answer: Any, test: Callable[[Any], bool], hint: str = "") -> bool:
        """Structure only (for written answers your instructor grades)."""
        if answer is None:
            return self._record(question, None, hint)
        try:
            ok = bool(test(answer))
        except Exception:
            ok = False
        if not ok:
            return self._record(question, False, hint)
        self.results[question] = "complete"
        print(f"✓ {question} complete (your instructor grades the content)")
        return True

    # -- summary --------------------------------------------------------------
    def summary(self) -> None:
        n = len(self.results)
        done = sum(v in ("correct", "complete") for v in self.results.values())
        print(f"Self-checks passed: {done} of {n}")
        for q, v in self.results.items():
            print(f"  {q:<5} {v}")
