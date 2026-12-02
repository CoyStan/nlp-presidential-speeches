# Grading note: notebook 8, "Audit a language model"

Students play a policy analyst auditing *SpeechWriter*, a vendor's AI drafting tool for a governor's office, using the models from notebooks 1-7. Allow about 90 minutes, or assign it as homework after notebook 7.

## What students submit

The completed `.ipynb` file. The last cell prints a scoreboard such as `Self-checks passed: 11 of 11`. Rerun the notebook yourself (*Runtime > Run all* in Colab) before grading: a self-check that fails stops the run at that question.

## Suggested points (100)

| Part | Questions | How it is checked | Points |
|---|---|---|---|
| 1 · Know the data | Q1 count of speeches, Q2 share of words before 1900 | Automatic | 10 |
| 2 · Probabilities | Q3 P("government" given "the federal"), Q4 most likely word after "my fellow" since 1945 | Automatic | 15 |
| 3 · Sampling | Q5 reproducible generation with a seed, Q6 multiple choice | Automatic | 15 |
| 4 · Memorization and sources | Q7 find the speaker and year, Q8 and Q9 multiple choice | Automatic | 20 |
| 5 · Memo | Q10 recommendation, risks, tests, human oversight | **You grade** with the rubric below | 40 |

The automatic checks recompute the expected answers from the data, so they stay correct if you swap in another corpus with the same columns. Multiple-choice answers are stored as short fingerprints (in `src/speechlm/assignment.py`), so the answer key is not visible in the notebook. A determined student could still work out the answers from the source code, so treat the automatic parts as practice with feedback and weight the memo accordingly.

## Memo rubric (40 points)

The self-check only confirms the memo is complete: a valid recommendation, 3+ risks, 2+ tests, and an oversight paragraph of 25+ words.

| Criterion | Excellent (full marks) | Adequate (about half) | Missing (0) |
|---|---|---|---|
| **Recommendation** (5) | Clear choice that follows from the risks and tests named | Choice stated but not connected to the evidence | None, or contradicts the memo |
| **Risks** (12) | Three or more distinct risks, each tied to a mechanism from the course (sampling, memorization, hallucination, training-data skew, tokenization, stale knowledge) and to this use case | Risks are generic ("AI can be wrong") or repeat each other | Fewer than three |
| **Tests** (12) | Each test could be run by someone else: what is tested, how many times, and what result would fail it (e.g. "ask 50 real resident questions 20 times each; fail if more than 2% of answers state an unsupported deadline") | Tests named but vague ("check accuracy") | Fewer than two |
| **Human oversight** (8) | Says which outputs need review, by whom, what is logged, and how residents contest an answer | Mentions review but not who, what or how | Missing |
| **Use of evidence** (3) | Refers to the student's own findings (Q2 corpus skew, Q5 seeds, Q7 the copied sentence) | Some reference | None |

## Making a new version

To reuse the assignment with different multiple-choice answers, edit the questions in the notebook and recompute the fingerprints:

```python
from speechlm.selfcheck import digest
digest("Q6", "b")   # paste the result into CHOICES in src/speechlm/assignment.py
```

Questions 1-4 and 7 can be pointed at different phrases or presidents by changing the matching method in `Assignment`.
