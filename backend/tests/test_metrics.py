"""Hand-checked cases for every metric."""
import math

import pytest

from app.services.metrics import (
    edit_distance, edit_similarity, exact_match, levenshtein_alignment, normalize_text, score_sample, token_accuracy,
    tokenize,
)


def test_tokenize_splits_digits_words_punctuation():
    assert tokenize("What is 1234?") == ["what", "is", "1", "2", "3", "4", "?"]
    assert tokenize("New  Delhi") == ["new", "delhi"]
    assert tokenize("a,b") == ["a", ",", "b"]
    assert tokenize("Paris", case_sensitive=True) == ["Paris"]


def test_normalize_collapses_whitespace_and_case():
    assert normalize_text("  Hello \n World ") == "hello world"
    assert normalize_text("Ａ") == "a"  # NFKC full-width


def test_exact_match():
    assert exact_match("Paris", " paris ") == 1.0
    assert exact_match("Paris", "paris", case_sensitive=True) == 0.0
    assert exact_match("8728", "8729") == 0.0
    assert exact_match("3 + 4", "3+4") == 0.0


def test_levenshtein_classic():
    assert levenshtein_alignment(list("kitten"), list("sitting")) == (3, 4)
    assert levenshtein_alignment([], ["a", "b"]) == (2, 0)
    assert levenshtein_alignment(["a"], ["a"]) == (0, 1)


def test_token_accuracy_substitution_equals_positionwise():
    # 2 of 4 digits wrong, same length -> 0.5
    assert token_accuracy("1234", "1243") == pytest.approx(0.5)
    assert edit_distance("1234", "1243") == 2


def test_token_accuracy_deletion_and_insertion():
    assert token_accuracy("1234", "124") == pytest.approx(3 / 4)
    assert edit_distance("1234", "124") == 1
    assert token_accuracy("1234", "12345") == pytest.approx(4 / 5)  # extra token is penalised
    # shifted sequence: positional comparison would give 0, alignment finds 4 matches
    assert token_accuracy("a b c d", "x a b c d") == pytest.approx(4 / 5)


def test_edit_similarity():
    assert edit_similarity("1234", "1234") == 1.0
    assert edit_similarity("1234", "5678") == 0.0
    assert edit_similarity("1234", "124") == pytest.approx(0.75)


def test_empty_strings():
    s = score_sample("", "")
    assert s.exact_match == 1.0 and s.token_accuracy == 1.0 and s.edit_similarity == 1.0 and s.edit_distance == 0
    s = score_sample("Paris", "")
    assert s.exact_match == 0.0 and s.token_accuracy == 0.0 and s.edit_distance == 1 and s.edit_similarity == 0.0


def test_sample_correct_ignores_spacing():
    s = score_sample("3 + 4", "3+4")
    assert s.sample_correct == 1.0 and s.exact_match == 0.0


def test_brier_only_with_probability():
    assert score_sample("a", "a").brier is None
    assert score_sample("a", "a", probability=0.8).brier == pytest.approx(0.04)
    assert score_sample("a", "b", probability=0.8).brier == pytest.approx(0.64)


def test_per_token_vs_exact_match_relationship():
    # With L independent tokens each right w.p. p, exact match ~ p^L: the metric is non-linear in p.
    ref = "1" * 5
    gens = ["11111", "11112", "11122", "11222"]
    ems = [exact_match(ref, g) for g in gens]
    tas = [token_accuracy(ref, g) for g in gens]
    assert ems == [1.0, 0.0, 0.0, 0.0]
    assert tas == pytest.approx([1.0, 0.8, 0.6, 0.4])
    assert not math.isnan(sum(tas))
