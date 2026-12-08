"""Generate the built-in demo dataset and the small sample CSV.

The demo is SIMULATED data, written to exercise the full pipeline. It mimics the mechanism described by
Schaeffer et al. (2023): a family of six models whose per-token correctness rises smoothly with log(model size).
Each answer token is correct independently with probability p(size); a wrong token is replaced by a
different token, and occasionally a token is dropped or an extra one is added. Nothing in the dashboard is
hard-coded from this script: the CSV is uploaded through the same validation and scoring pipeline as user data.

Tasks
  * 4-digit addition       — answers of 4–5 digit tokens (all-or-nothing metric needs every digit right)
  * sequence copying       — repeat 8 letters; longer answers make exact match even harsher
  * capital cities         — one- or two-word answers; per-token and per-sample metrics nearly coincide

Run:  python scripts/generate_demo_data.py
"""
from __future__ import annotations

import csv
import math
import random
import string
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"
SEED = 2023
N_PER_TASK = 60

MODELS = [("lens-10M", "10M"), ("lens-50M", "50M"), ("lens-250M", "250M"),
          ("lens-1.2B", "1.2B"), ("lens-6B", "6B"), ("lens-30B", "30B")]

CAPITALS = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Canada", "Ottawa"),
    ("Egypt", "Cairo"), ("Norway", "Oslo"), ("Chile", "Santiago"), ("India", "New Delhi"), ("Spain", "Madrid"),
    ("Italy", "Rome"), ("Ghana", "Accra"), ("Nepal", "Kathmandu"), ("Cuba", "Havana"), ("Poland", "Warsaw"),
    ("Vietnam", "Hanoi"), ("Austria", "Vienna"), ("Greece", "Athens"), ("Turkey", "Ankara"), ("Mexico", "Mexico City"),
    ("Brazil", "Brasilia"), ("Sweden", "Stockholm"), ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Hungary", "Budapest"),
    ("Morocco", "Rabat"), ("Thailand", "Bangkok"), ("Argentina", "Buenos Aires"), ("Finland", "Helsinki"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Qatar", "Doha"), ("Belgium", "Brussels"), ("Denmark", "Copenhagen"), ("Uganda", "Kampala"),
    ("Colombia", "Bogota"), ("Australia", "Canberra"), ("Pakistan", "Islamabad"), ("Nigeria", "Abuja"), ("Germany", "Berlin"),
    ("Romania", "Bucharest"), ("Senegal", "Dakar"), ("Jordan", "Amman"), ("Lebanon", "Beirut"), ("Bolivia", "La Paz"),
    ("Ukraine", "Kyiv"), ("Malaysia", "Kuala Lumpur"), ("Tunisia", "Tunis"), ("Ecuador", "Quito"), ("Mongolia", "Ulaanbaatar"),
    ("Iceland", "Reykjavik"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Ethiopia", "Addis Ababa"),
    ("Venezuela", "Caracas"), ("Uruguay", "Montevideo"), ("Paraguay", "Asuncion"), ("Zambia", "Lusaka"), ("Latvia", "Riga"),
]
WRONG_CITIES = ["London", "Sydney", "Toronto", "Mumbai", "Lagos", "Geneva", "Milan", "Osaka", "Porto", "Cape Town",
                "Rio", "Munich", "Chicago", "Dubai", "Krakow"]


def per_token_p(size_label: str, task: str) -> float:
    """Smooth, monotone per-token accuracy in log10(size)."""
    size = {"M": 1e6, "B": 1e9}[size_label[-1]] * float(size_label[:-1])
    t = (math.log10(size) - 7) / (math.log10(3e10) - 7)  # 0 for 10M .. 1 for 30B
    if task == "capital cities":
        return 0.25 + 0.62 * t   # knowledge task: gradual under every metric
    return 0.42 + 0.56 * t       # 0.42 -> 0.98 per token


def corrupt_tokens(tokens: list[str], p: float, alphabet: list[str], rng: random.Random) -> list[str]:
    out = []
    for tok in tokens:
        if rng.random() < p:
            out.append(tok)
            continue
        r = rng.random()
        if r < 0.8:
            out.append(rng.choice([a for a in alphabet if a != tok]))   # substitution
        elif r < 0.9:
            continue                                                   # deletion
        else:
            out.extend([tok, rng.choice(alphabet)])                    # insertion
    return out


def build_items(rng: random.Random) -> list[tuple[str, str, str]]:
    items = []
    for _ in range(N_PER_TASK):
        a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
        items.append(("4-digit addition", f"What is {a} + {b}?", str(a + b)))
    for _ in range(N_PER_TASK):
        seq = " ".join(rng.choice(string.ascii_lowercase) for _ in range(8))
        items.append(("sequence copying", f"Repeat exactly: {seq}", seq))
    for country, capital in CAPITALS[:N_PER_TASK]:
        items.append(("capital cities", f"What is the capital of {country}?", capital))
    return items


def generate(rng: random.Random, task: str, expected: str, p: float) -> str:
    if task == "4-digit addition":
        return "".join(corrupt_tokens(list(expected), p, list(string.digits), rng))
    if task == "sequence copying":
        return " ".join(corrupt_tokens(expected.split(), p, list(string.ascii_lowercase), rng))
    # Capital cities: the model either knows the answer or names a plausible wrong city.
    if rng.random() < p:
        return expected
    return rng.choice(WRONG_CITIES)


def main() -> None:
    rng = random.Random(SEED)
    items = build_items(rng)
    rows = []
    for model, size in MODELS:
        for task, prompt, expected in items:
            p = per_token_p(size, task)
            generated = generate(rng, task, expected, p)
            n_tok = len(expected.replace(" ", "")) if task != "capital cities" else 1
            # Simulated self-reported confidence: the chance the whole answer is right, plus noise.
            conf = min(0.99, max(0.01, p ** n_tok + rng.gauss(0, 0.08)))
            rows.append({"model_name": model, "model_size": size, "task": task, "input": prompt,
                         "expected_output": expected, "generated_output": generated, "confidence": f"{conf:.3f}"})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["model_name", "model_size", "task", "input", "expected_output", "generated_output", "confidence"]
    with open(OUT_DIR / "demo_dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Small template users can download and edit: a few rows per model, no confidence column.
    template = [r for r in rows if r["input"] in {items[0][1], items[N_PER_TASK][1], items[2 * N_PER_TASK][1]}]
    with open(OUT_DIR / "sample_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields[:-1], extrasaction="ignore")
        w.writeheader()
        w.writerows(template)
    print(f"Wrote {len(rows)} demo rows and {len(template)} template rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
