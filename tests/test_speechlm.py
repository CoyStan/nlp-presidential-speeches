"""Fast tests on toy text, plus a few checks against the real corpus."""

import math

import numpy as np
import pandas as pd
import pytest

from speechlm.attention import attention, softmax
from speechlm.data import load_speeches
from speechlm.embeddings import WordVectors
from speechlm.ngrams import NGramModel
from speechlm.sampling import apply_temperature, apply_top_k
from speechlm.tokens import Vocabulary, bpe_encode, detokenize, tokenize, train_bpe
from collections import Counter

TOY = [
    tokenize("the public debt is large. the public lands are vast."),
    tokenize("the public debt must be paid. my public life is over."),
]


# ------------------------------------------------------------------ tokens
def test_tokenize_lowercases_and_splits_punctuation():
    assert tokenize("The Nation's self-government, now!") == [
        "the", "nation's", "self-government", ",", "now", "!"
    ]


def test_tokenize_normalizes_curly_apostrophes():
    assert tokenize("Nation’s") == ["nation's"]


def test_detokenize_round_trip():
    text = "the public debt is large. it must be paid, now."
    assert detokenize(tokenize(text)) == text


def test_vocabulary_maps_unknown_to_zero():
    v = Vocabulary(["a", "b", "a"])
    assert v.encode(["a", "zzz"]) == [v.stoi["a"], 0]
    assert v.decode([0]) == ["<unk>"]


def test_bpe_learns_frequent_pieces():
    merges = train_bpe(Counter({"public": 50, "publish": 20, "republic": 10}), num_merges=12)
    pieces = bpe_encode("public", merges)
    assert "".join(pieces) == "public"
    assert len(pieces) < len("public")


# ------------------------------------------------------------------ n-grams
def test_bigram_probabilities_match_hand_counts():
    m = NGramModel(2).fit(TOY)
    probs = m.next_word_probs("public")
    # "public" is followed by debt x2, lands x1, life x1
    assert probs["debt"] == pytest.approx(0.5)
    assert probs["lands"] == pytest.approx(0.25)
    assert probs.sum() == pytest.approx(1.0)


def test_trigram_uses_two_words_of_context():
    m = NGramModel(3).fit(TOY)
    assert list(m.next_word_probs("my public").index) == ["life"]
    assert set(m.next_word_probs("the public").index) == {"debt", "lands"}


def test_short_context_falls_back_to_lower_order_table():
    m = NGramModel(4).fit(TOY)
    assert m.next_word_probs("public")["debt"] == pytest.approx(0.5)


def test_unseen_context_has_no_counts():
    m = NGramModel(2).fit(TOY)
    assert not m.has_seen("zebra")
    assert m.has_seen("public")


def test_generation_is_reproducible_with_seed():
    m = NGramModel(2).fit(TOY)
    a = m.generate("the", 10, seed=3)
    b = m.generate("the", 10, seed=3)
    assert a == b and len(a) == 10


def test_greedy_generation_picks_most_likely_word():
    m = NGramModel(2).fit(TOY)
    assert m.generate("public", 1, temperature=0) == ["debt"]


def test_perplexity_is_infinite_without_smoothing_and_finite_with_it():
    m = NGramModel(2).fit(TOY)
    unseen = [tokenize("the debt is public.")]
    assert math.isinf(m.perplexity(unseen, k=0))
    assert math.isfinite(m.perplexity(unseen, k=0.1))
    assert math.isfinite(m.perplexity(unseen, lambdas=[0.2, 0.8]))


@pytest.mark.parametrize("context", ["the", "."])  # "." also ends a speech
def test_add_k_probabilities_sum_to_one(context):
    m = NGramModel(2).fit(TOY)
    words = [w for w in m.vocab.itos if w != "<s>"]
    total = sum(math.exp(m.log_probs([context, w], k=0.5)[1]) for w in words)
    assert total == pytest.approx(1.0)


def test_log_probs_agree_with_next_word_probs():
    m = NGramModel(2).fit(TOY)
    assert math.exp(m.log_probs([".", "the"])[1]) == pytest.approx(m.next_word_probs(".")["the"])


def test_unigram_probabilities_ignore_padding():
    m = NGramModel(3).fit(TOY)
    words = [w for w in m.vocab.itos if w != "<s>"]
    total = sum(math.exp(m.log_probs([w], lambdas=[1.0, 0.0, 0.0])[0]) for w in words)
    assert total == pytest.approx(1.0, abs=1e-6)


def test_string_context_is_tokenized():
    m = NGramModel(2).fit(TOY)
    assert m.next_word_probs("Public,").empty  # "," is its own token, so the context is ","
    assert m.next_word_probs("The PUBLIC")["debt"] == pytest.approx(0.5)


def test_top_k_zero_means_no_limit():
    p = pd.Series([0.5, 0.3, 0.2], index=list("abc"))
    assert len(apply_top_k(p, 0)) == 3


# ------------------------------------------------------------------ sampling
def test_temperature_sharpens_and_flattens():
    p = pd.Series([0.6, 0.3, 0.1], index=list("abc"))
    assert apply_temperature(p, 0.5)["a"] > 0.6
    assert apply_temperature(p, 2.0)["a"] < 0.6
    assert apply_temperature(p, 1.0).to_numpy() == pytest.approx(p.to_numpy())
    assert apply_temperature(p, 0)["a"] == 1.0


def test_top_k_keeps_k_words():
    p = pd.Series([0.5, 0.3, 0.2], index=list("abc"))
    out = apply_top_k(p, 2)
    assert list(out.index) == ["a", "b"] and out.sum() == pytest.approx(1)


# ------------------------------------------------------------------ attention
def test_attention_rows_sum_to_one_and_respect_causality():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.standard_normal((4, 8)) for _ in range(3))
    out, w = attention(Q, K, V)
    assert out.shape == (4, 8)
    assert w.sum(axis=1) == pytest.approx(np.ones(4))
    assert np.allclose(np.triu(w, 1), 0)


def test_softmax_is_shift_invariant():
    x = np.array([1.0, 2.0, 3.0])
    assert softmax(x) == pytest.approx(softmax(x + 100))


# ------------------------------------------------------------------ embeddings
def test_word_vectors_on_toy_corpus():
    docs = [tokenize("the cat sat on the mat. the dog sat on the rug.")] * 20
    wv = WordVectors.fit(docs, vocab_size=20, dim=3, window=2)
    assert wv.most_similar("cat", k=3).shape == (3,)
    assert -1.0 <= wv.similarity("cat", "dog") <= 1.0


# ------------------------------------------------------------------ transformer
def test_tiny_transformer_forward_shape():
    torch = pytest.importorskip("torch")
    from speechlm.transformer import Config, TinyGPT

    m = TinyGPT(Config(vocab_size=50, context=8, d_model=16, n_heads=2, n_layers=1))
    logits = m(torch.zeros(2, 8, dtype=torch.long))
    assert logits.shape == (2, 8, 50)
    maps = m.attention_maps()
    assert maps[0].shape == (2, 8, 8)


def test_evaluate_keeps_eval_mode():
    pytest.importorskip("torch")
    from speechlm.transformer import Config, TinyGPT, evaluate

    m = TinyGPT(Config(vocab_size=50, context=8, d_model=16, n_heads=2, n_layers=1)).eval()
    evaluate(m, np.arange(200) % 50, n_batches=1, batch_size=2)
    assert not m.training


# ------------------------------------------------------------------ real data
@pytest.fixture(scope="module")
def speeches():
    return load_speeches()


def test_corpus_loads_and_dedupes(speeches):
    assert len(speeches) == 1034
    assert not speeches.duplicated(["title", "date"]).any()
    assert speeches["url"].str.startswith("https://millercenter.org/").all()
    assert speeches["date"].is_monotonic_increasing


def test_the_public_is_followed_by_debt_or_lands(speeches):
    sample = [tokenize(t) for t in speeches.transcript]
    m = NGramModel(3).fit(sample)
    top = list(m.next_word_probs("the public").index[:3])
    assert {"debt", "lands"} <= set(top)


# ------------------------------------------------------------------ self-checks
def test_selfcheck_pending_pass_and_fail(capsys):
    from speechlm.selfcheck import SelfCheck

    c = SelfCheck()
    c.number("A", None, 3)
    c.number("B", 3.0004, 3)
    with pytest.raises(AssertionError, match="C not yet"):
        c.text("C", "nope", "yes", hint="try again")
    assert c.results == {"A": "not answered", "B": "correct", "C": "not yet"}
    assert "not answered yet" in capsys.readouterr().out


def test_selfcheck_choice_uses_salted_digest():
    from speechlm.assignment import CHOICES
    from speechlm.selfcheck import SelfCheck, digest

    assert digest("Q1", " B ") == digest("Q1", "b") != digest("Q2", "b")
    assert set(CHOICES) == {"Q6", "Q8", "Q9"} and all(len(v) == 12 for v in CHOICES.values())
    c = SelfCheck()
    assert c.choice("Qx", "b", digest("Qx", "b"))


def test_selfcheck_complete_marks_structure_only():
    from speechlm.selfcheck import SelfCheck

    c = SelfCheck()
    assert c.complete("Memo", {"x": 1}, lambda m: m["x"] == 1)
    assert c.results["Memo"] == "complete"
    with pytest.raises(AssertionError):
        c.complete("Memo2", {}, lambda m: m["missing"])


def test_assignment_blank_answers_never_fail():
    from speechlm.assignment import Assignment

    a = Assignment()
    for q in ["q1", "q2", "q3", "q4", "q5", "q6", "q8", "q9", "q10"]:
        getattr(a, q)(None)
    a.q7(None, None)
    assert set(a.results.values()) == {"not answered"}
