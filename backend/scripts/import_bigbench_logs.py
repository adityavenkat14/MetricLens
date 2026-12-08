"""Build a MetricLens dataset from BIG-bench full logs (real BIG-G model generations).

Source
  google/BIG-bench, bigbench/benchmark_tasks/arithmetic/results/full-logs_BIG-G_BIG-G-sparse.tar.lrz
  (Git LFS, sha256 20a689e0ae295a76f3dfd1fbe9f39bb0cedee2853657e0945a734712f921631e). The archive holds one
  JSON log per model; this script reads the greedy-decoding BIG-G logs, full-log_BIG-G_<size>_T=0.json, for
  12 sizes from 2m to 128b non-embedding parameters.

Unpacking (needs lrzip; on Windows run inside WSL):
  mkdir -p ~/bigbench_arith
  lrzcat full-logs_BIG-G_BIG-G-sparse.tar.lrz | tar -x -C ~/bigbench_arith --wildcards 'full-log_BIG-G_*_T=0.json'

What goes into the CSV (one row per model x question)
  task             "N-digit <operation>" (one BIG-bench subtask each, e.g. arithmetic:3_digit_addition)
  input            the final question of the prompt, with the answer choices BIG-bench showed the model
  expected_output  the BIG-bench target
  generated_output BIG-bench's post-processed model output (`output`: truncated at the stop string), stripped
  model_name       "BIG-G <size>"; model_size = the log's non_embedding_params (the size the names refer to)
  Only one shot setting is used (default 3-shot), so every model sees the same prompts.
  No probability column: the generation logs hold no answer confidences, so Brier is not computed.

Check
  For every model and subtask the script recomputes exact match on the stripped output and compares it with
  BIG-bench's own `exact_str_match` score stored in the same log; it stops if any cell differs.

Usage (from backend/):
  python scripts/import_bigbench_logs.py --logs-dir \\\\wsl.localhost\\Ubuntu\\home\\<user>\\bigbench_arith
  python scripts/import_bigbench_logs.py --logs-dir <dir> --operation multiplication --shots 2
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
OUT_DIR = BACKEND / "data" / "external"
SIZES = ["2m", "16m", "53m", "125m", "244m", "422m", "1b", "2b", "4b", "8b", "27b", "128b"]
OPERATIONS = ["addition", "subtraction", "multiplication", "division"]


def targets_of(sample: dict) -> list[str]:
    t = sample["targets"]
    t = ast.literal_eval(t) if isinstance(t, str) else t  # logs store either a dict or its repr
    return [str(k) for k in (t.keys() if isinstance(t, dict) else t)]


def final_question(prompt: str) -> str:
    """The last Q/A block of a few-shot prompt, as one line: 'What is 888 plus 998? (choices: 1886, 3476, ...)'."""
    block = prompt.rsplit("Q:", 1)[-1]
    question = block.split("\n", 1)[0].strip()
    choices = re.findall(r"^\s*choice:\s*(.+?)\s*$", block, re.M)
    return f"{question} (choices: {', '.join(choices)})" if choices else question


def convert(logs_dir: Path, operation: str, shots: int, family: str = "BIG-G") -> Path:
    rows = []
    for size in SIZES:
        f = logs_dir / f"full-log_{family}_{size}_T=0.json"
        if not f.exists():
            sys.exit(f"Missing {f.name} in {logs_dir}. See the unpacking command at the top of this script.")
        log = json.loads(f.read_text(encoding="utf-8"))
        params = int(log["model"]["non_embedding_params"])
        reference = {(s["subtask_description"], s["number_of_shots"]): s["score_dict"]["exact_str_match"]
                     for s in log["scores"]}
        line = []
        for digits in range(1, 6):
            sub = f"arithmetic:{digits}_digit_{operation}"
            query = next((q for q in log["queries"] if q["function"] == "generate_text"
                          and q["task"] == sub and q["shots"] == shots), None)
            if query is None:
                sys.exit(f"{family} {size}: no generate_text log for {sub} at {shots} shots.")
            correct = 0
            for s in query["samples"]:
                tgts = targets_of(s)
                out = s["output"].strip()
                correct += out in tgts
                rows.append({"model_name": f"{family} {size}", "model_size": params,
                             "task": f"{digits}-digit {operation}", "input": final_question(s["input"]),
                             "expected_output": tgts[0], "generated_output": out})
            acc = correct / len(query["samples"])
            if abs(acc - reference[(sub, shots)]) > 1e-9:
                sys.exit(f"{family} {size} {sub}: exact match {acc:.4f} differs from BIG-bench's "
                         f"exact_str_match {reference[(sub, shots)]:.4f}; not writing.")
            line.append(f"{digits}d={acc:.2f}")
        print(f"  {family} {size:>5} ({params:>13,} params)  " + "  ".join(line) + "  (matches BIG-bench)")
    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f"bigbench_arithmetic_{operation}_{shots}shot_{family.replace('-', '').lower()}.csv"
    out.to_csv(dest, index=False, encoding="utf-8")
    print(f"  wrote {dest.relative_to(BACKEND)}: {len(out):,} rows, "
          f"{out['model_name'].nunique()} models, {out['task'].nunique()} tasks")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert BIG-bench arithmetic full logs to a MetricLens CSV.")
    ap.add_argument("--logs-dir", type=Path, required=True, help="folder with full-log_BIG-G_<size>_T=0.json files")
    ap.add_argument("--operation", choices=OPERATIONS, default="addition")
    ap.add_argument("--shots", type=int, choices=[0, 1, 2, 3], default=3)
    args = ap.parse_args()
    print(f"BIG-bench arithmetic, {args.operation}, {args.shots}-shot:")
    convert(args.logs_dir, args.operation, args.shots)


if __name__ == "__main__":
    main()
