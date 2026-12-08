"""Build MetricLens datasets from real model outputs on GSM8K.

Source
  GSM8K test set (openai/gsm8k, 1,319 grade-school maths problems) as evaluated by the original
  Hugging Face Open LLM Leaderboard (5-shot, lm-evaluation-harness). The leaderboard published every
  model's generated text per question in `open-llm-leaderboard-old/details_<org>__<model>` datasets.
  This script downloads those per-question files for one model family and converts them to the
  MetricLens CSV format.

What goes into the CSV
  input            the GSM8K question
  expected_output  the reference final answer: the number after "####" in the official solution from the
                   openai/gsm8k test split, matched to each leaderboard row by question text
  generated_output the model's final answer, extracted with the harness's own rule:
                   first match of r"#### (\\-?[0-9\\.\\,]+)", commas removed; empty if the model gave none
  task             GSM8K questions grouped by the number of digits in the reference answer
                   (mirrors the "target string length" analysis in Schaeffer et al. 2023)
  model_name, model_size  from the leaderboard repository name (nominal parameter counts)
  No probability column: the leaderboard logs contain no answer confidences, so Brier is not computed.

Check
  For every model the script recomputes correctness with the extraction rule above and compares it
  with the leaderboard's stored `acc` flag; it stops if they disagree on any question.

Usage (from backend/):
  python scripts/import_gsm8k_leaderboard.py --family qwen1.5
  python scripts/import_gsm8k_leaderboard.py --family pythia
  python scripts/import_gsm8k_leaderboard.py --family all
Downloads are cached in data/external/raw/; CSVs are written to data/external/.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
OUT_DIR = BACKEND / "data" / "external"
RAW_DIR = OUT_DIR / "raw"
BASE = "https://huggingface.co/datasets/open-llm-leaderboard-old/details_{repo}/resolve/main/{path}"
# Official GSM8K test split: the source of every reference answer (some leaderboard files omit it).
GSM8K_TEST = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"

# (leaderboard repo suffix, file path inside it, display name, nominal parameter count)
FAMILIES: dict[str, list[tuple[str, str, str, str]]] = {
    "qwen1.5": [
        ("Qwen__Qwen1.5-0.5B", "2024-02-18T05-36-23.375709/details_harness|gsm8k|5_2024-02-18T05-36-23.375709.parquet", "Qwen1.5-0.5B", "0.5B"),
        ("Qwen__Qwen1.5-1.8B", "2024-02-18T05-41-51.154248/details_harness|gsm8k|5_2024-02-18T05-41-51.154248.parquet", "Qwen1.5-1.8B", "1.8B"),
        ("Qwen__Qwen1.5-4B", "2024-02-18T06-08-09.461574/details_harness|gsm8k|5_2024-02-18T06-08-09.461574.parquet", "Qwen1.5-4B", "4B"),
        ("Qwen__Qwen1.5-7B", "2024-02-18T05-44-30.760692/details_harness|gsm8k|5_2024-02-18T05-44-30.760692.parquet", "Qwen1.5-7B", "7B"),
        ("Qwen__Qwen1.5-14B", "2024-02-29T19-03-16.730634/details_harness|gsm8k|5_2024-02-29T19-03-16.730634.parquet", "Qwen1.5-14B", "14B"),
        ("Qwen__Qwen1.5-72B", "2024-02-18T21-24-58.616285/details_harness|gsm8k|5_2024-02-18T21-24-58.616285.parquet", "Qwen1.5-72B", "72B"),
    ],
    # pythia-1b, -2.8b and -6.9b have no public per-question GSM8K details on the old leaderboard.
    "pythia": [
        ("EleutherAI__pythia-70m", "2023-10-21T22-56-50.140170/details_harness|gsm8k|5_2023-10-21T22-56-50.140170.parquet", "pythia-70m", "70M"),
        ("EleutherAI__pythia-160m", "2023-10-19T00-42-11.960734/details_harness|gsm8k|5_2023-10-19T00-42-11.960734.parquet", "pythia-160m", "160M"),
        ("EleutherAI__pythia-410m", "2023-11-13T14-11-57.049362/details_harness|gsm8k|5_2023-11-13T14-11-57.049362.parquet", "pythia-410m", "410M"),
        ("EleutherAI__pythia-1.4b", "2024-04-30T22-21-43.849863/details_harness|gsm8k|5_2024-04-30T22-21-43.849863.parquet", "pythia-1.4b", "1.4B"),
        ("EleutherAI__pythia-12b", "2023-10-12T13-49-53.203420/details_harness|gsm8k|5_2023-10-12T13-49-53.203420.parquet", "pythia-12b", "12B"),
    ],
}

ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")  # lm-evaluation-harness GSM8K answer rule


def extract(text: str) -> str:
    m = ANS_RE.search(text or "")
    return m.group(1).strip().replace(",", "") if m else ""


def digit_group(answer: str) -> str:
    n = len(re.sub(r"\D", "", answer.split(".")[0]))
    return "GSM8K, 1-2 digit answer" if n <= 2 else ("GSM8K, 3 digit answer" if n == 3 else "GSM8K, 4+ digit answer")


def download(url: str, dest: Path, label: str) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "metriclens-dataset-import"})
    print(f"  downloading {label} ...", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest.with_suffix(".part"), "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    dest.with_suffix(".part").replace(dest)
    return dest


def _key(q: str) -> str:
    return " ".join(str(q).split())


def load_reference() -> dict[str, str]:
    """Question text -> reference final answer, from the official openai/gsm8k test split."""
    f = download(GSM8K_TEST, RAW_DIR / "openai_gsm8k_test.parquet", "openai/gsm8k test split")
    ref = pd.read_parquet(f, columns=["question", "answer"])
    table: dict[str, str] = {}
    for q, a in zip(ref["question"], ref["answer"]):
        ans = extract(a)
        if table.get(_key(q), ans) != ans:
            sys.exit(f"openai/gsm8k has conflicting answers for one question: {q[:80]}")
        table[_key(q)] = ans
    print(f"  reference: {len(ref):,} GSM8K test questions ({len(table):,} distinct)")
    return table


def _read_details(f: Path) -> pd.DataFrame:
    """Both leaderboard schemas: 2023 files (question/answer/acc) and 2024 files (example/metrics.acc)."""
    df = pd.read_parquet(f)
    question = df["question"] if "question" in df else df["example"]
    acc = df["acc"] if "acc" in df else df["metrics"].map(lambda m: m["acc"])
    return pd.DataFrame({"question": question, "predictions": df["predictions"], "acc": acc.astype(bool)})


def convert(family: str, reference: dict[str, str]) -> Path:
    rows = []
    print(f"{family}:")
    for repo, path, name, size in FAMILIES[family]:
        url = BASE.format(repo=repo, path=urllib.parse.quote(path))
        df = _read_details(download(url, RAW_DIR / family / f"{name}.parquet", repo))
        keys = df["question"].map(_key)
        missing = int((~keys.isin(reference)).sum())
        if missing:
            sys.exit(f"{name}: {missing} question(s) not found in the openai/gsm8k test split; not writing.")
        gold = keys.map(reference)
        pred = df["predictions"].map(lambda p: extract(p[0] if len(p) else ""))
        ours = gold == pred
        mismatch = int((ours != df["acc"]).sum())
        if mismatch:
            sys.exit(f"{name}: extraction disagrees with the leaderboard's acc on {mismatch} question(s); not writing.")
        print(f"  {name:<14} n={len(df):>5}  accuracy={ours.mean():.4f}  (matches leaderboard acc)  "
              f"no '####' answer: {(pred == '').mean():.1%}")
        rows.append(pd.DataFrame({
            "model_name": name, "model_size": size, "task": gold.map(digit_group),
            "input": df["question"].str.strip(), "expected_output": gold, "generated_output": pred,
        }))
    out = pd.concat(rows, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f"gsm8k_{family.replace('.', '')}_leaderboard.csv"
    out.to_csv(dest, index=False, encoding="utf-8")
    counts = out[out["model_name"] == out["model_name"].iloc[0]]["task"].value_counts().sort_index()
    print(f"  wrote {dest.relative_to(BACKEND)}: {len(out):,} rows; questions per task: "
          + ", ".join(f"{k.split(', ')[1]} = {v}" for k, v in counts.items()))
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", choices=[*FAMILIES, "all"], default="qwen1.5")
    args = ap.parse_args()
    reference = load_reference()
    for fam in (FAMILIES if args.family == "all" else [args.family]):
        convert(fam, reference)


if __name__ == "__main__":
    main()
