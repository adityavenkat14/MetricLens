"""Evaluation metrics. Pure functions, no I/O, fully unit-tested (tests/test_metrics.py).

Tokenisation
------------
`tokenize()` lower-cases (unless case_sensitive), applies Unicode NFKC normalisation, and splits text into:
  * single digits          "1234"   -> ["1", "2", "3", "4"]
  * runs of letters        "Paris"  -> ["paris"]
  * single punctuation     "a, b."  -> ["a", ",", "b", "."]
Whitespace is a separator only. Digits are split individually so that multi-digit arithmetic answers are
scored digit by digit, the same per-token view used in Schaeffer et al. (2023).

Token alignment (Token-Level Accuracy)
-------------------------------------
Generated and reference token sequences are aligned with the minimum-edit-distance (Levenshtein) alignment,
recovered by back-tracing the DP table (ties broken: match/substitute, then delete, then insert).
    token_accuracy = (# aligned positions where the tokens are identical) / max(|ref|, |gen|)
When both sequences have equal length and differ only by substitutions, this equals plain position-wise
accuracy. Dividing by max(|ref|, |gen|) means extra (hallucinated) tokens lower the score, as do missing ones.

Other metrics (per sample)
--------------------------
  exact_match       1 if the normalised strings are identical (NFKC, trimmed, whitespace collapsed,
                    lower-cased unless case_sensitive), else 0.
  sample_correct    1 if the token sequences are identical, else 0. Unlike exact_match this ignores spacing
                    differences ("3 + 4" vs "3+4"), so it measures whether the whole answer is right.
  edit_distance     token-level Levenshtein distance (insertions, deletions, substitutions, each cost 1).
  edit_similarity   1 - edit_distance / max(|ref|, |gen|)   (1.0 when both are empty).
  brier             (probability - exact_match)^2, only when the dataset supplies a probability.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\d|[^\W\d_]+|[^\w\s]|_", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str, case_sensitive: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _WS_RE.sub(" ", text).strip()
    return text if case_sensitive else text.casefold()


def tokenize(text: str, case_sensitive: bool = False) -> list[str]:
    return _TOKEN_RE.findall(normalize_text(text, case_sensitive))


def levenshtein_alignment(ref: list[str], gen: list[str]) -> tuple[int, int]:
    """Return (edit_distance, matched_tokens) for the minimum-edit alignment of two token lists."""
    n, m = len(ref), len(gen)
    if n == 0 or m == 0:
        return max(n, m), 0
    # DP table of distances.
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == gen[j - 1] else 1
            row[j] = min(prev[j - 1] + cost, prev[j] + 1, row[j - 1] + 1)
    # Back-trace to count matches on one optimal alignment.
    i, j, matches = n, m, 0
    while i > 0 and j > 0:
        cost = 0 if ref[i - 1] == gen[j - 1] else 1
        if dp[i][j] == dp[i - 1][j - 1] + cost:
            matches += 1 - cost
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return dp[n][m], matches


@dataclass(frozen=True)
class SampleScores:
    exact_match: float
    sample_correct: float
    token_accuracy: float
    edit_distance: float
    edit_similarity: float
    ref_tokens: int
    gen_tokens: int
    brier: float | None = None


def exact_match(expected: str, generated: str, case_sensitive: bool = False) -> float:
    return float(normalize_text(expected, case_sensitive) == normalize_text(generated, case_sensitive))


def token_accuracy(expected: str, generated: str, case_sensitive: bool = False) -> float:
    ref, gen = tokenize(expected, case_sensitive), tokenize(generated, case_sensitive)
    denom = max(len(ref), len(gen))
    if denom == 0:
        return 1.0
    _, matches = levenshtein_alignment(ref, gen)
    return matches / denom


def edit_distance(expected: str, generated: str, case_sensitive: bool = False) -> int:
    dist, _ = levenshtein_alignment(tokenize(expected, case_sensitive), tokenize(generated, case_sensitive))
    return dist


def edit_similarity(expected: str, generated: str, case_sensitive: bool = False) -> float:
    ref, gen = tokenize(expected, case_sensitive), tokenize(generated, case_sensitive)
    denom = max(len(ref), len(gen))
    if denom == 0:
        return 1.0
    dist, _ = levenshtein_alignment(ref, gen)
    return 1.0 - dist / denom


def brier_component(probability: float | None, correct: float) -> float | None:
    if probability is None:
        return None
    return (float(probability) - float(correct)) ** 2


def score_sample(expected: str, generated: str, probability: float | None = None,
                 case_sensitive: bool = False) -> SampleScores:
    ref, gen = tokenize(expected, case_sensitive), tokenize(generated, case_sensitive)
    denom = max(len(ref), len(gen))
    dist, matches = levenshtein_alignment(ref, gen)
    em = exact_match(expected, generated, case_sensitive)
    return SampleScores(
        exact_match=em,
        sample_correct=float(ref == gen),
        token_accuracy=1.0 if denom == 0 else matches / denom,
        edit_distance=float(dist),
        edit_similarity=1.0 if denom == 0 else 1.0 - dist / denom,
        ref_tokens=len(ref),
        gen_tokens=len(gen),
        brier=brier_component(probability, em),
    )


# Metric catalogue shown in the UI and used by the agent. "direction" says whether higher is better.
METRICS: dict[str, dict] = {
    "exact_match": {
        "label": "Exact Match Accuracy",
        "short": "Exact Match",
        "direction": "higher",
        "kind": "discontinuous",
        "range": "0–1",
        "definition": "Share of samples whose normalised generated answer is character-for-character identical to the reference "
                      "(Unicode NFKC, trimmed, whitespace collapsed, case-insensitive by default).",
        "why": "All-or-nothing: a single wrong token scores 0. Schaeffer et al. show such metrics can make smooth per-token "
               "improvement look like a sudden jump.",
    },
    "sample_correct": {
        "label": "Sample-Level Accuracy",
        "short": "Sample Acc.",
        "direction": "higher",
        "kind": "discontinuous",
        "range": "0–1",
        "definition": "Share of samples whose full token sequence equals the reference token sequence. Ignores spacing "
                      "differences (\"3 + 4\" vs \"3+4\") that Exact Match would count as wrong.",
        "why": "Also all-or-nothing per sample; usually close to Exact Match.",
    },
    "token_accuracy": {
        "label": "Token-Level Accuracy",
        "short": "Token Acc.",
        "direction": "higher",
        "kind": "continuous",
        "range": "0–1",
        "definition": "Matched tokens in the minimum-edit-distance alignment ÷ max(|reference|, |generated|). Digits are "
                      "separate tokens; words and punctuation are tokens.",
        "why": "Gives partial credit, so it tracks gradual improvement that all-or-nothing metrics hide.",
    },
    "edit_similarity": {
        "label": "Normalized Edit Similarity",
        "short": "Edit Sim.",
        "direction": "higher",
        "kind": "continuous",
        "range": "0–1",
        "definition": "1 − token edit distance ÷ max(|reference|, |generated|). 1 means identical.",
        "why": "A continuous, length-normalised closeness score; the paper's Token Edit Distance analogue.",
    },
    "edit_distance": {
        "label": "Average Token Edit Distance",
        "short": "Edit Dist.",
        "direction": "lower",
        "kind": "continuous",
        "range": "0–∞",
        "definition": "Mean number of token insertions, deletions and substitutions needed to turn the generated answer into "
                      "the reference.",
        "why": "Not normalised by length; compare it within a task, where answer lengths are similar.",
    },
    "brier": {
        "label": "Brier Score",
        "short": "Brier",
        "direction": "lower",
        "kind": "continuous",
        "range": "0–1",
        "definition": "Mean of (supplied probability − exact-match correctness)². Only computed when the dataset provides a "
                      "probability/confidence column; never estimated.",
        "why": "Measures calibration of the model's own confidence. Lower is better.",
    },
}

CORE_METRICS = ["exact_match", "sample_correct", "token_accuracy", "edit_similarity", "edit_distance"]
