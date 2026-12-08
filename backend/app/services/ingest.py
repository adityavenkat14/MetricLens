"""CSV ingestion and validation.

Uploaded files are untrusted. This module:
  * enforces size / row / field-length limits,
  * checks for the required columns and suggests close matches when one is missing,
  * parses optional `model_size` ("125M", "1.3B", "7e9", ...) and optional probability columns,
  * flags (but never executes or obeys) text that looks like instructions aimed at an LLM.
"""
from __future__ import annotations

import difflib
import io
import math
import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

REQUIRED_COLUMNS = ["model_name", "task", "input", "expected_output", "generated_output"]
OPTIONAL_COLUMNS = ["model_size", "probability"]
PROBABILITY_ALIASES = ["probability", "confidence", "prob", "p_correct"]

_SIZE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+(?:e[+-]?[0-9]+)?)\s*([kmbt]|thousand|million|billion|trillion)?\s*(?:params?|parameters)?\s*$", re.I)
_SIZE_MULT = {
    None: 1.0, "k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6,
    "b": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12,
}
_INJECTION_PATTERNS = re.compile(
    r"(?:ignore (?:all |any )?(?:previous|prior|above) (?:instructions|prompts)|disregard (?:the )?(?:system|previous)|"
    r"you are now|system prompt|<\s*/?\s*(?:system|assistant|tool)\s*>|act as (?:an? )?(?:admin|developer))",
    re.I,
)


class DatasetValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class ParsedDataset:
    df: pd.DataFrame
    has_model_size: bool
    has_probability: bool
    warnings: list[str] = field(default_factory=list)
    original_columns: list[str] = field(default_factory=list)

    @property
    def n_models(self) -> int:
        return int(self.df["model_name"].nunique())

    @property
    def n_tasks(self) -> int:
        return int(self.df["task"].nunique())


def parse_model_size(value: object) -> float | None:
    """Parse a model-size string into a parameter count. Returns None if not parseable."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value > 0 else None
    text = str(value).strip().replace(",", "").replace("_", "")
    if not text:
        return None
    m = _SIZE_RE.match(text)
    if not m:
        return None
    number = float(m.group(1))
    unit = m.group(2).lower() if m.group(2) else None
    size = number * _SIZE_MULT[unit]
    return size if size > 0 else None


def _normalise_header(name: str) -> str:
    name = unicodedata.normalize("NFKC", str(name)).strip().lower()
    return re.sub(r"[\s\-]+", "_", name)


def _decode(raw: bytes) -> tuple[str, list[str]]:
    for enc in ("utf-8-sig",):
        try:
            return raw.decode(enc), []
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("cp1252"), ["File was not valid UTF-8; decoded as Windows-1252. Check special characters."]
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(["File is not a readable text CSV (could not decode as UTF-8)."]) from exc


def _clean_text(value: str, limit: int) -> tuple[str, bool]:
    # Strip control characters except newline / tab; keep content otherwise verbatim.
    cleaned = "".join(ch for ch in value if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    truncated = len(cleaned) > limit
    return (cleaned[:limit] if truncated else cleaned), truncated


def validate_csv(raw: bytes, filename: str, *, max_bytes: int, max_rows: int, max_field_chars: int) -> ParsedDataset:
    errors: list[str] = []
    warnings: list[str] = []

    if not filename.lower().endswith(".csv"):
        raise DatasetValidationError([f"'{filename}' is not a .csv file."])
    if len(raw) == 0:
        raise DatasetValidationError(["The file is empty."])
    if len(raw) > max_bytes:
        raise DatasetValidationError([f"File is {len(raw) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB."])

    text, enc_warnings = _decode(raw)
    warnings += enc_warnings

    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_filter=False)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(["The CSV has no header row or no data."]) from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError([f"Could not parse CSV: {str(exc).splitlines()[0]}"]) from exc

    original_columns = list(df.columns)
    df.columns = [_normalise_header(c) for c in df.columns]
    if df.columns.duplicated().any():
        dups = sorted(set(df.columns[df.columns.duplicated()]))
        raise DatasetValidationError([f"Duplicate column names after normalisation: {', '.join(dups)}."])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        unused = [c for c in df.columns if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS + PROBABILITY_ALIASES]
        for col in missing:
            hint = difflib.get_close_matches(col, unused, n=1, cutoff=0.6)
            errors.append(f"Missing required column '{col}'" + (f" (did you mean '{hint[0]}'?)" if hint else "") + ".")
        errors.append(f"Required columns: {', '.join(REQUIRED_COLUMNS)}. Optional: model_size, probability (or confidence).")
        raise DatasetValidationError(errors)

    if len(df) == 0:
        raise DatasetValidationError(["The CSV has a header but no data rows."])
    if len(df) > max_rows:
        raise DatasetValidationError([f"The CSV has {len(df):,} rows; the limit is {max_rows:,}."])

    # Text fields: strip control characters, enforce length limits.
    truncated_rows = 0
    for col in REQUIRED_COLUMNS:
        cleaned = df[col].map(lambda v: _clean_text(str(v), max_field_chars))
        df[col] = cleaned.map(lambda t: t[0])
        truncated_rows += int(cleaned.map(lambda t: t[1]).sum())
    if truncated_rows:
        warnings.append(f"{truncated_rows} field value(s) exceeded {max_field_chars} characters and were truncated.")

    for col in ("model_name", "task"):
        df[col] = df[col].str.strip()

    empty_model = df.index[df["model_name"] == ""].tolist()
    if empty_model:
        errors.append(f"{len(empty_model)} row(s) have an empty model_name (rows: {_rows(empty_model)}).")
    empty_expected = df.index[df["expected_output"].str.strip() == ""].tolist()
    if empty_expected:
        errors.append(f"{len(empty_expected)} row(s) have an empty expected_output (rows: {_rows(empty_expected)}). A reference answer is required.")

    empty_task = int((df["task"] == "").sum())
    if empty_task:
        df.loc[df["task"] == "", "task"] = "unspecified"
        warnings.append(f"{empty_task} row(s) had no task; they were grouped under 'unspecified'.")
    empty_generated = int((df["generated_output"].str.strip() == "").sum())
    if empty_generated:
        warnings.append(f"{empty_generated} row(s) have an empty generated_output; they are scored as incorrect.")

    # Optional: model_size
    has_model_size = False
    if "model_size" in df.columns:
        sizes = df["model_size"].map(parse_model_size)
        raw_nonempty = df["model_size"].str.strip() != ""
        unparsed = df.index[raw_nonempty & sizes.isna()].tolist()
        if unparsed:
            warnings.append(f"{len(unparsed)} model_size value(s) could not be parsed (rows: {_rows(unparsed)}). Use numbers like 125M, 1.3B or 7e9.")
        df["model_size_value"] = sizes
        per_model = df.groupby("model_name")["model_size_value"].agg(lambda s: s.dropna().unique().tolist())
        inconsistent = [m for m, vals in per_model.items() if len(vals) > 1]
        missing_size = [m for m, vals in per_model.items() if len(vals) == 0]
        if inconsistent:
            warnings.append(f"Models with more than one model_size: {', '.join(inconsistent)}. Scaling analysis is disabled.")
        if missing_size and len(missing_size) < len(per_model):
            warnings.append(f"Models without a model_size: {', '.join(missing_size)}. Scaling analysis is disabled; models are compared as versions.")
        has_model_size = not inconsistent and not missing_size
        if has_model_size:
            df["model_size_value"] = df["model_name"].map({m: vals[0] for m, vals in per_model.items()})
        else:
            df["model_size_value"] = None
    else:
        df["model_size_value"] = None
        warnings.append("No model_size column: models are compared as versions/categories; no scaling relationship is assumed.")

    # Optional: probability / confidence (for the Brier score). Never fabricated.
    has_probability = False
    prob_col = next((c for c in PROBABILITY_ALIASES if c in df.columns), None)
    if prob_col:
        probs = pd.to_numeric(df[prob_col].replace("", None), errors="coerce")
        bad = df.index[(df[prob_col].str.strip() != "") & (probs.isna() | (probs < 0) | (probs > 1))].tolist()
        if bad:
            errors.append(f"Column '{prob_col}' must contain probabilities between 0 and 1 (invalid rows: {_rows(bad)}).")
        missing_p = int(probs.isna().sum())
        if missing_p and missing_p < len(df):
            warnings.append(f"{missing_p} row(s) have no {prob_col}; the Brier score uses only rows that have one.")
        df["probability_value"] = probs
        has_probability = bool(probs.notna().any()) and not bad
    else:
        df["probability_value"] = None

    # Untrusted-content scan (informational; content is never treated as instructions).
    suspicious = int(
        df[["input", "expected_output", "generated_output"]]
        .apply(lambda col: col.str.contains(_INJECTION_PATTERNS, na=False))
        .any(axis=1)
        .sum()
    )
    if suspicious:
        warnings.append(
            f"{suspicious} row(s) contain text that looks like instructions to an AI system. "
            "MetricLens treats all dataset text as data only; this is noted for your awareness."
        )

    counts = df.groupby("model_name").size()
    if counts.min() < 30:
        warnings.append(f"Some models have fewer than 30 samples (min {int(counts.min())}); confidence intervals will be wide.")

    if errors:
        raise DatasetValidationError(errors)

    df = df.reset_index(drop=True)
    return ParsedDataset(df=df, has_model_size=has_model_size, has_probability=has_probability,
                         warnings=warnings, original_columns=original_columns)


def _rows(idx: list[int], limit: int = 5) -> str:
    # +2: one for the header row, one for 1-based numbering, so this matches a spreadsheet's row number.
    shown = ", ".join(str(i + 2) for i in idx[:limit])
    return shown + (" ..." if len(idx) > limit else "")
