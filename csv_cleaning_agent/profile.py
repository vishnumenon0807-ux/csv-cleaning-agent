"""Profile a messy table into a compact summary.

The profile is the only thing the LLM planner sees, never the raw rows, so it
has to be small (one entry per column, short value lists) while still showing
every problem a cleaning step could fix.

Private mode (the default) also leaves out actual values for columns that hold
personal data: the planner sees formats and counts for a phone column, but no
phone numbers.

Usage:
    python -m csv_cleaning_agent.profile data/orders_messy.csv
    python -m csv_cleaning_agent.profile report.xlsx --sheet Orders --hide salary,notes
    python -m csv_cleaning_agent.profile data/orders_messy.csv --show-values
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import warnings
from pathlib import Path

import pandas as pd

from .io import DEFAULT_SAMPLE_ROWS, Loaded, load_table

DISGUISED_NULLS = {"", "na", "n/a", "null", "none", "nan", "-", "--", "?", "missing"}
CURRENCY_RE = re.compile(r"(?i)^\s*(rs\.?|inr|₹|\$|€|£)\s*")
LOW_CARDINALITY = 40   # list every distinct value below this
FUZZY_CUTOFF = 0.8
PATTERN_THRESHOLD = 0.8
DATE_CHECK_SAMPLE = 5_000   # date parsing is slow per value; estimate from a sample

# ---------- personal-data detection ----------

SENSITIVE_KINDS = {"person_name", "email", "phone", "address", "date_of_birth", "gov_id", "bank"}

# Matched against the lower-cased, stripped header.
HEADER_HINTS = [
    ("person_name", r"^(customer|client|contact|employee|user|student|patient|full|first|"
                    r"last|middle|person|owner|holder|father'?s?|mother'?s?)?[ _\-]*name$"),
    ("email", r"e-?mail"),
    ("phone", r"phone|mobile|\bmob\b|whatsapp|\btel\b|contact (no|number)"),
    ("address", r"address|street|\baddr\b"),
    ("date_of_birth", r"\bdob\b|birth"),
    ("gov_id", r"aadhaa?r|\bpan\b|passport|\bssn\b|voter|national id"),
    ("bank", r"account (no|number)|\bifsc\b|\biban\b|card (no|number)|\bupi\b"),
]

# Matched against values, for columns whose header gives nothing away.
VALUE_PATTERNS = [
    ("email", r"^[\w.+\-]+@[\w\-]+(\.[\w\-]+)+$"),
    ("gov_id", r"^[A-Z]{5}\d{4}[A-Z]$"),                 # Indian PAN
    ("gov_id", r"^\d{4} \d{4} \d{4}$"),                  # Aadhaar as usually written
    ("phone", r"^(\+?\d{1,3}[\s\-]?)?\(?\d{2,5}\)?[\s\-]?\d{3,5}[\s\-]?\d{3,5}$"),
]


def looks_like(header: str, values: pd.Series) -> str | None:
    h = header.strip().lower()
    for kind, pattern in HEADER_HINTS:
        if re.search(pattern, h):
            return kind
    if values.empty:
        return None
    for kind, pattern in VALUE_PATTERNS:
        if values.str.fullmatch(pattern).mean() >= PATTERN_THRESHOLD:
            if kind == "phone" and values.str.count(r"\d").median() < 10:
                continue  # short digit strings are more likely IDs or amounts
            return kind
    return None


# ---------- helpers ----------

def shapes_of(values: pd.Series) -> pd.Series:
    """'+91 98765 43210' -> '+99 99999 99999'. Shows formats at a glance."""
    return (values.str.replace(r"[0-9]", "9", regex=True)
                  .str.replace(r"[^\W\d_]", "a", regex=True)   # letters in any script
                  .str.slice(0, 24))


def to_number(values: pd.Series) -> pd.Series:
    cleaned = values.str.replace(CURRENCY_RE, "", regex=True).str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned.str.strip(), errors="coerce")


def date_parse_ratio(values: pd.Series) -> float:
    if len(values) > DATE_CHECK_SAMPLE:
        values = values.sample(DATE_CHECK_SAMPLE, random_state=0)
    # Pure numbers parse as odd dates, so only try values with a separator or a letter.
    candidates = values[values.str.contains(r"[/\-.,: ]|[A-Za-z]", regex=True)]
    candidates = candidates[pd.to_numeric(candidates, errors="coerce").isna()]
    if candidates.empty:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(candidates, errors="coerce", format="mixed", dayfirst=True)
    return round(parsed.notna().sum() / len(values), 3)


def fuzzy_groups(distinct: list[str]) -> list[list[str]]:
    """Group values that look like typos or case variants of each other."""
    norm = {v: v.strip().lower() for v in distinct}
    seen: set[str] = set()
    groups = []
    for v in distinct:
        if v in seen:
            continue
        group = [w for w in distinct if w not in seen and (
            norm[w] == norm[v]
            or difflib.SequenceMatcher(None, norm[w], norm[v]).ratio() >= FUZZY_CUTOFF)]
        if len(group) > 1:
            groups.append(group)
            seen.update(group)
    return groups


# ---------- profiling ----------

def profile_column(name: str, raw: pd.Series, hide_values: bool = False,
                   private: bool = True) -> dict:
    raw = raw.fillna("")
    stripped = raw.str.strip()
    is_null = stripped.str.lower().isin(DISGUISED_NULLS)
    values = stripped[~is_null]

    kind = looks_like(name, values)
    hidden = hide_values or (private and kind in SENSITIVE_KINDS)

    info: dict = {
        "looks_like": kind,
        "values_hidden": hidden,
        "missing": int(is_null.sum()),
        "missing_tokens": sorted(set(raw[is_null])),
        "entirely_empty": bool(is_null.all()),
        "distinct": int(values.nunique()),
        "padded_whitespace": int((raw != stripped).sum()),
        "double_spaces": int(values.str.contains("  ", regex=False).sum()),
    }
    if values.empty:
        return info

    plain_numeric = pd.to_numeric(values, errors="coerce")
    loose_numeric = to_number(values)
    info["numeric_ratio"] = round(plain_numeric.notna().mean(), 3)
    info["numeric_after_cleanup_ratio"] = round(loose_numeric.notna().mean(), 3)
    info["date_ratio"] = date_parse_ratio(values)
    if info["date_ratio"] > 0.5:
        # 05/02/2025 could be 5 Feb or 2 May. Count values where both readings are valid.
        parts = values.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}").dropna().astype(int)
        info["ambiguous_day_month"] = int(((parts[0] <= 12) & (parts[1] <= 12)).sum())
        # 25/03/2025 can only be day-first; 03/25/2025 only month-first.
        info["day_first_evidence"] = int(((parts[0] > 12) & (parts[1] <= 12)).sum())
        info["month_first_evidence"] = int(((parts[1] > 12) & (parts[0] <= 12)).sum())
        info["two_digit_years"] = int(values.str.contains(r"^\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2}$").sum())
        info["has_time"] = int(values.str.contains(r"\d{1,2}:\d{2}").sum())

    if loose_numeric.notna().mean() > 0.8:
        nums = loose_numeric.dropna()
        q1, q3 = nums.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = nums[(nums < q1 - 3 * iqr) | (nums > q3 + 3 * iqr)]
        summary = {"min": float(nums.min()), "median": float(nums.median()),
                   "max": float(nums.max()), "outliers": int(len(outliers)),
                   "all_whole_numbers": bool((nums % 1 == 0).all())}
        if not hidden:
            summary["outlier_examples"] = [float(x) for x in outliers.head(5)]
        info["numeric_summary"] = summary

    shapes = shapes_of(values).value_counts()
    info["formats"] = {k: int(v) for k, v in shapes.head(6).items()}

    # Near 1.0 with a few repeats usually means an ID column with duplicated rows.
    info["unique_ratio"] = round(info["distinct"] / len(values), 3)
    info["has_case_variants"] = bool(values.str.lower().nunique() < info["distinct"])

    if hidden:
        return info  # formats and counts only, no actual values
    if info["distinct"] <= LOW_CARDINALITY:
        counts = values.value_counts()
        info["values"] = {k: int(v) for k, v in counts.items()}
        groups = fuzzy_groups(list(counts.index))
        if groups:
            info["similar_values"] = groups
    else:
        info["examples"] = values.drop_duplicates().sample(
            min(6, info["distinct"]), random_state=0).tolist()
    return info


def header_issues(columns: list[str]) -> list[str]:
    issues = []
    stems = {c for c in columns}
    for c in columns:
        if c.startswith("Unnamed: "):
            issues.append(f"{c!r}: blank header")
            continue
        if c != c.strip():
            issues.append(f"{c!r}: leading/trailing spaces")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", c.strip()):
            issues.append(f"{c!r}: not snake_case")
        base, dot, suffix = c.rpartition(".")
        if dot and suffix.isdigit() and base in stems:
            issues.append(f"{c!r}: duplicate of header {base!r}")
    return issues


def profile(loaded: Loaded, private: bool = True, hide_columns: set[str] | None = None) -> dict:
    df, info = loaded.df, loaded.info
    hide_columns = hide_columns or set()

    source = info.to_dict()
    if private:
        # Malformed rows hold raw values; keep only their field counts.
        source["bad_line_examples"] = [f"{len(r)} fields" for r in info.bad_line_examples]

    normalised = df.apply(lambda s: s.fillna("").str.strip().str.lower()
                          .str.replace(r"\s+", " ", regex=True))
    scope = "in_sample" if info.sampled else "in_file"
    result = {
        "source": source,
        "rows": info.total_rows,
        "columns": len(df.columns),
        "header_issues": header_issues(list(df.columns)),
        "exact_duplicate_rows": info.exact_duplicate_rows,
        f"duplicates_after_normalising_text_{scope}": int(normalised.duplicated().sum()),
        "column_profiles": {
            c: profile_column(c, df[c], hide_values=c in hide_columns or c.strip() in hide_columns,
                              private=private)
            for c in df.columns
        },
    }
    # Plain Python types only (no numpy scalars), so the profile can be checkpointed and sent as JSON.
    return json.loads(json.dumps(result, ensure_ascii=False, default=_plain))


def _plain(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Profile a messy CSV or Excel file.")
    ap.add_argument("path")
    ap.add_argument("--sheet", help="Excel sheet name (default: first sheet)")
    ap.add_argument("--show-values", action="store_true",
                    help="include values of personal-data columns (off by default)")
    ap.add_argument("--hide", default="", help="comma-separated columns whose values to hide")
    ap.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    ap.add_argument("--out", type=Path, help="where to write the JSON (default: next to the input)")
    args = ap.parse_args(argv)

    loaded = load_table(args.path, sheet=args.sheet, sample_rows=args.sample_rows)
    hide = {c.strip() for c in args.hide.split(",") if c.strip()}
    result = profile(loaded, private=not args.show_values, hide_columns=hide)

    text = json.dumps(result, indent=2, ensure_ascii=False)
    out = args.out or Path(args.path).with_suffix(".profile.json")
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nsaved -> {out}  ({len(json.dumps(result, ensure_ascii=False))} chars)", file=sys.stderr)


if __name__ == "__main__":
    main()
