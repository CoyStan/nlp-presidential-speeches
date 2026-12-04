# How LLMs are built, told through 230 years of presidential speeches

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/01_corpus_and_tokens.ipynb)
[![Tests](https://github.com/CoyStan/nlp-presidential-speeches/actions/workflows/ci.yml/badge.svg)](https://github.com/CoyStan/nlp-presidential-speeches/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-lightgrey.svg)](LICENSE-CONTENT)

A hands-on course for **public administration and public policy students** on how large language models (LLMs) like ChatGPT work. You build one, step by step, from every U.S. presidential speech in the Miller Center archive: 1,034 speeches, George Washington to Joe Biden, 4.5 million words.

No prior coding is required. Every notebook runs in the browser on Google Colab, explains each step in plain language, and ends with what it means for government.

**[Try the interactive explorer](https://coystan.github.io/nlp-presidential-speeches/#next).** Compare what the model predicts after "the public" and "my public" without installing anything.

<p align="center">
  <img src="docs/assets/context-changes-predictions.png" alt="Changing one word changes the prediction. After 'the public', the model might predict 'debt' or 'lands'. After 'my public', it might predict 'life' or 'trust'." width="100%">
</p>

[See how the model uses these predictions to write a sentence.](docs/assets/how-an-llm-writes.svg)

## What you will find out

- Why "the public ___" predicts *debt* and *lands*, but "my public ___" predicts *life*, and why that one extra word is the key idea behind every LLM.
- Why the same question gets a different answer each time, and what that means for audit trails.
- Why a model that memorizes its training data is a privacy risk.
- How "welfare" moved from *happiness and prosperity* (1789-1899) to *reform, recipients and rolls* (1945-2023), and how a model picks that up.
- How to train a small GPT-style transformer on a laptop.
- Why the model confidently says the Constitution was adopted in **1868**, and how to evaluate AI tools before an agency relies on them.

## Learning path

<p align="center">
  <img src="docs/assets/learning-path.svg" alt="Seven notebooks: 1 corpus and tokens, 2 next-word probabilities, 3 generating text, 4 why n-grams break, 5 embeddings, 6 attention and a tiny transformer, 7 hallucination and governance." width="100%">
</p>

| # | Notebook | You will | Policy question | Open |
|---|---|---|---|---|
| 1 | [Corpus & tokens](notebooks/01_corpus_and_tokens.ipynb) | Inspect and clean the data, split text into tokens, learn sub-word tokenization | What data went in, and whose voice is missing? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/01_corpus_and_tokens.ipynb) |
| 2 | [Next-word probabilities](notebooks/02_next_word_probabilities.ipynb) | Build bigram and trigram models by counting, trace predictions to sources | Can we tell where a model's output came from? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/02_next_word_probabilities.ipynb) |
| 3 | [Generating text](notebooks/03_generating_text.ipynb) | Greedy decoding, sampling, seeds, temperature, top-k | How do we reproduce and audit AI output? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/03_generating_text.ipynb) |
| 4 | [Why n-grams break](notebooks/04_why_ngrams_break.ipynb) | Measure sparsity and perplexity, catch the model copying speeches | What are the privacy risks of memorization? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/04_why_ngrams_break.ipynb) |
| 5 | [Embeddings](notebooks/05_embeddings.ipynb) | Build word vectors, map policy vocabulary, track meaning across eras | How do models absorb bias, and how do we audit it? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/05_embeddings.ipynb) |
| 6 | [Attention & a tiny GPT](notebooks/06_attention_and_transformers.ipynb) | Compute attention by hand, train a transformer, look inside it | What changes between our model and ChatGPT? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/06_attention_and_transformers.ipynb) |
| 7 | [Hallucination & governance](notebooks/07_hallucination_and_governance.ipynb) | Catch false "facts", build retrieval with citations, write an evaluation checklist | How should an agency evaluate an AI system? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/07_hallucination_and_governance.ipynb) |
| 8 | [Assignment: audit a language model](notebooks/08_assignment.ipynb) | Audit a vendor's AI tool for a governor's office: 9 self-checked questions and a recommendation memo | Would you sign this contract, and on what conditions? | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CoyStan/nlp-presidential-speeches/blob/main/notebooks/08_assignment.ipynb) |

Each notebook takes 45 to 60 minutes in class; the assignment takes about 90 minutes and checks answers as students go ([grading note](docs/assignment-grading.md)). Notebooks 1 to 5 and 7 run in under two minutes. Notebook 6 trains a model for about three minutes on a CPU (faster with Colab's free GPU).

## Quick start

### Students: in your browser (nothing to install)

1. Click an **Open in Colab** badge above. You need a Google account.
2. Run the first cell (*Setup*). It downloads this repository and the speeches into your Colab session.
3. Read top to bottom and run each cell with **Shift + Enter**. Try the exercises marked **Try it**.

### Students: on your own computer

You need Python 3.10 or newer and `git`.

```bash
git clone https://github.com/CoyStan/nlp-presidential-speeches.git
cd nlp-presidential-speeches
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # includes PyTorch (CPU) for notebook 6
jupyter lab notebooks/
```

### Try it from the command line

After installing, ask the model what comes next, or let it write:

```bash
speechlm next "my public"
speechlm generate "my fellow citizens" --temperature 0.8 --samples 3 --seed 1
```

```text
  34.8%  #################                                   life
   8.7%  ####                                                trust
   8.7%  ####                                                conduct
```

### Instructors

See the **[instructor guide](docs/instructor-guide.md)** for session plans, learning objectives, discussion prompts, assignments and common student questions. The notebooks are self-contained, so you can teach any subset. Notebooks 1-3 and 7 make a short module on their own.

## Web explorer

The [live explorer](https://coystan.github.io/nlp-presidential-speeches/) runs entirely in the browser. It has three parts:

- **Next word.** Type a phrase and see which words presidents said next. Switch between all speeches, 1789-1899 and 1945-2023, or **compare eras** side by side. Then let the model write: drag the temperature slider and the same random draws are replayed, so you see only what temperature changes.
- **How a model reads words.** Paste any text and watch it split into sub-word tokens. Agency jargon (FOIA, OMB apportionments) and Spanish need about twice as many tokens per word as plain English, with a live chart.
- **Inside the tiny GPT.** Point at any word in famous passages (Roosevelt, Kennedy, Eisenhower, Wilson and others) to see which earlier words each attention head looked at, what the model expected next, and how surprised it was. Two passages come from speeches the model never saw.

To try it locally:

```bash
python -m http.server -d docs 8000   # then open http://localhost:8000
```

## From a model output to an agency decision

<p align="center">
  <img src="docs/assets/verify-an-ai-claim.png" alt="An analyst checks an AI draft that incorrectly dates the U.S. Constitution to 1868. Grant was discussing Arkansas's constitution. The U.S. Constitution was ratified in 1788." width="100%">
</p>

In [lesson 7](notebooks/07_hallucination_and_governance.ipynb), trace the wrong date to a real speech, then test whether the sources a model retrieves actually support its answer. Use what you found in the [vendor audit assignment](notebooks/08_assignment.ipynb).

## Repository layout

```text
notebooks/          the seven lessons (executed, so outputs show on GitHub)
src/speechlm/       small, readable Python package used by the notebooks
  data.py           load and de-duplicate the speeches; keyword-in-context search
  tokens.py         tokenizer, vocabulary, byte-pair encoding
  ngrams.py         n-gram language model, perplexity, generation
  sampling.py       temperature and top-k
  embeddings.py     co-occurrence, PPMI and SVD word vectors
  attention.py      attention in plain NumPy
  transformer.py    a tiny GPT in PyTorch
  cli.py            the `speechlm` command
  selfcheck.py      friendly self-checks used by the assignment
  assignment.py     the assignment's answer checks
data/               the speeches (see data/README.md for source and license)
models/             the pretrained tiny GPT used in notebook 6
outputs/            next-word tables as CSV, for Excel or Google Sheets
docs/               web explorer, diagrams, instructor guide
scripts/            rebuild outputs, explorer data, the model; run all notebooks
tests/              automated tests
archive/            the original 2023 exploration notebook
```

## The data

The speeches come from the [Miller Center of Public Affairs](https://millercenter.org/the-presidency/presidential-speeches) at the University of Virginia, which publishes them as [downloadable data](https://data.millercenter.org/) and states that the speeches are in the public domain. The file is about 25 MB, small enough for regular Git (no Git LFS needed).

The data has quirks worth teaching: 6 duplicated speeches, leftover HTML codes in 223 transcripts, a few speeches given before or after a presidency, and uneven coverage across presidents. See **[data/README.md](data/README.md)** for the full data card and the requested citation.

## For maintainers

```bash
pip install -e ".[dev,transformer]"
pytest                                   # unit tests (about 30 seconds)
python scripts/run_notebooks.py          # execute every notebook, save outputs
SPEECHLM_FAST=1 python scripts/run_notebooks.py --check   # quick check, used in CI
python scripts/make_outputs.py           # rebuild outputs/*.csv
python scripts/build_explorer_data.py    # rebuild docs/data/ngrams-*.json and tokenizer.json
python scripts/train_transformer.py      # retrain models/tiny-gpt-speeches.pt
python scripts/build_attention_data.py   # rebuild docs/data/attention.json from the model
pip install playwright && playwright install chromium   # optional: browser tests for docs/
```

## License and citation

This repository has three parts, each under its own terms:

| What | License |
|---|---|
| **Code**: everything in `src/`, `scripts/`, `tests/`, code cells in the notebooks, and the JavaScript in `docs/index.html` | [MIT](LICENSE) |
| **Course content**: notebook text, the instructor guide, grading note, README, diagrams in `docs/assets/`, and the explorer's text | [CC BY 4.0](LICENSE-CONTENT) |
| **Speech transcripts** in `data/` | Public domain, provided by the Miller Center ([details](data/README.md)) |

You are welcome to reuse and adapt the course, including in your own classes. Please credit it as:

> "How LLMs are built, told through 230 years of presidential speeches" by Quetzali Ramirez Guillen, licensed under CC BY 4.0. https://github.com/CoyStan/nlp-presidential-speeches

and cite the speeches as the Miller Center requests:

> Miller Center of Public Affairs, University of Virginia. "Presidential Speeches: Downloadable Data." data.millercenter.org.

Created by Quetzali Ramirez Guillen, originally as course material for a public administration class.
