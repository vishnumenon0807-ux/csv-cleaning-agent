"""Cleaning functions shared by the engine and by exported standalone scripts.

`csv-clean export-script` copies this file's source into the script it writes,
so it must only import pandas, the standard library and (for phone numbers)
`phonenumbers`. Functions that can fail on a value return
(new_series, failed_mask): failed values become missing and the mask says which.
"""
import re
import warnings

import pandas as pd

DEFAULT_MISSING_TOKENS = ["", "na", "n/a", "null", "none", "nan", "-", "--", "?", "missing", "#n/a"]
CURRENCY_PATTERN = r"(?i)^\s*(rs\.?|inr|usd|eur|gbp|₹|\$|€|£)\s*|\s*(rs\.?|inr|usd|eur|gbp|₹|\$|€|£)\s*$"


def snake_case(name):
    out = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    out = re.sub(r"_+", "_", out)
    if not out:
        return "column"
    return out if not out[0].isdigit() else "col_" + out


def _text(s):
    """Non-missing values as str; missing stays missing."""
    return s.astype("string")


def strip_whitespace(s, collapse_internal=True):
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return s
    out = _text(s).str.strip()
    if collapse_internal:
        out = out.str.replace(r"\s+", " ", regex=True)
    return out.astype(object).where(s.notna(), pd.NA)


def standardise_missing(s, tokens):
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return s
    lowered = {t.strip().lower() for t in tokens}
    is_missing = _text(s).str.strip().str.lower().isin(lowered).fillna(False).astype(bool)
    return s.astype(object).mask(is_missing, pd.NA)


def change_case(s, case):
    t = _text(s)
    if case == "lower":
        out = t.str.lower()
    elif case == "upper":
        out = t.str.upper()
    elif case == "title":
        out = t.str.title()
    else:
        raise ValueError(f"unknown case: {case}")
    return out.astype(object).where(s.notna(), pd.NA)


def map_values(s, pairs, case_insensitive=True):
    """pairs: list of (from, to). Matching ignores surrounding whitespace."""
    key = _text(s).str.strip()
    if case_insensitive:
        key = key.str.lower()
        lookup = {str(f).strip().lower(): t for f, t in pairs}
    else:
        lookup = {str(f).strip(): t for f, t in pairs}
    mapped = key.map(lookup)
    return s.astype(object).where(mapped.isna(), mapped.astype(object))


def regex_replace(s, pattern, replacement):
    out = _text(s).str.replace(pattern, replacement, regex=True)
    return out.astype(object).where(s.notna(), pd.NA)


def parse_numbers(s, decimal=".", thousands=",", integer=False, percent=False):
    if pd.api.types.is_numeric_dtype(s):
        return s, pd.Series(False, index=s.index)
    t = _text(s).str.strip()
    t = t.str.replace(CURRENCY_PATTERN, "", regex=True)
    if percent:
        t = t.str.replace(r"\s*%$", "", regex=True)
    t = t.str.replace(r"\s+", "", regex=True)
    # Accountants write negatives as (1,200.00)
    t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    if thousands:
        t = t.str.replace(thousands, "", regex=False)
    if decimal != ".":
        t = t.str.replace(decimal, ".", regex=False)
    out = pd.to_numeric(t, errors="coerce")
    if percent:
        out = out / 100
    failed = s.notna() & out.isna()
    if integer:
        not_whole = out.notna() & (out % 1 != 0)
        failed = failed | not_whole
        out = out.mask(not_whole).round().astype("Int64")
    return out, failed


def parse_dates(s, formats=(), dayfirst=True, output_format="auto"):
    """Try ISO 8601 first, then each format in order, then a mixed-format fallback.

    ISO comes first on purpose: with dayfirst=True the fallback parser reads
    2025-08-10 as 8 October.
    """
    t = _text(s).str.strip()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pd.to_datetime(t, format="ISO8601", errors="coerce")
        for fmt in formats:
            todo = out.isna() & t.notna()
            if not todo.any():
                break
            out = out.where(~todo, pd.to_datetime(t[todo], format=fmt, errors="coerce"))
        todo = out.isna() & t.notna()
        if todo.any():
            out = out.where(~todo, pd.to_datetime(t[todo], format="mixed", dayfirst=dayfirst,
                                                  errors="coerce"))
    out = pd.to_datetime(out, errors="coerce")
    failed = s.notna() & out.isna()
    if output_format == "auto":
        has_time = (out.dropna().dt.normalize() != out.dropna()).any()
        output_format = "%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d"
    text = out.dt.strftime(output_format)
    return text.astype(object).where(out.notna(), pd.NA), failed


def normalise_phone(s, default_region=None, strict=False):
    """Format numbers as E.164 (+919876543210). Needs the `phonenumbers` package."""
    import phonenumbers

    cache = {}

    def one(value):
        if value in cache:
            return cache[value]
        result = None
        try:
            num = phonenumbers.parse(value, default_region)
            ok = phonenumbers.is_valid_number(num) if strict else phonenumbers.is_possible_number(num)
            if ok:
                result = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)
        except phonenumbers.NumberParseException:
            result = None
        cache[value] = result
        return result

    t = _text(s).str.strip()
    out = t.map(lambda v: one(v) if isinstance(v, str) else None)
    out = out.astype(object).where(out.notna(), pd.NA)
    failed = s.notna() & out.isna()
    return out, failed


def parse_booleans(s, true_values, false_values):
    t = _text(s).str.strip().str.lower()
    trues = {v.lower() for v in true_values}
    falses = {v.lower() for v in false_values}
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[t.isin(trues).fillna(False).astype(bool)] = True
    out[t.isin(falses).fillna(False).astype(bool)] = False
    failed = s.notna() & out.isna()
    return out, failed


def scale_where(s, factor, greater_than=None, less_than=None):
    """Multiply values in a range by factor, e.g. amounts entered in paise (factor 0.01)."""
    nums = pd.to_numeric(s, errors="coerce")
    hit = nums.notna()
    if greater_than is not None:
        hit &= nums > greater_than
    if less_than is not None:
        hit &= nums < less_than
    return nums.where(~hit, nums * factor), hit


def outlier_mask(s, k=3.0):
    nums = pd.to_numeric(s, errors="coerce")
    q1, q3 = nums.quantile(0.25), nums.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=s.index)
    return (nums < q1 - k * iqr) | (nums > q3 + k * iqr)


def fill_missing(s, value):
    return s.astype(object).where(s.notna(), value)
