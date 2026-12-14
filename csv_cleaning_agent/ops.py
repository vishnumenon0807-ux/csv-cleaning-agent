"""The fixed set of cleaning operations a recipe can use.

Each operation is a small typed model with three jobs:
  run(df)       apply it, reporting failures and dropped rows
  code()        the same step as pandas code, for exported scripts
  review_note() why a person should approve it first, or None if it is safe

The planner (rules or LLM) can only choose from these, so it can never run
arbitrary code on the data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Literal, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from . import runtime as rt


@dataclass
class Outcome:
    df: pd.DataFrame
    failures: dict[str, pd.Series] = field(default_factory=dict)  # column -> mask of failed cells
    problem: str = ""                                            # what "failed" means for this op
    dropped: pd.DataFrame | None = None                          # rows removed by this op
    flagged: dict[str, pd.Series] = field(default_factory=dict)  # cells noted but not changed


class ValuePair(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    from_: str = Field(alias="from")
    to: str


def _norm(v: str) -> str:
    return " ".join(str(v).split()).lower()


class OpBase(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    reason: str = Field("", description="One sentence: why this step is needed.")

    def columns_read(self) -> list[str]:
        cols = getattr(self, "columns", None)
        if cols:
            return list(cols)
        col = getattr(self, "column", None)
        return [col] if col else []

    def review_note(self, profile: dict | None = None) -> str | None:
        return None

    def describe(self) -> str:
        return self.op

    def _all_or(self, df: pd.DataFrame, cols: list[str] | None) -> list[str]:
        return list(df.columns) if not cols else cols


# ---------- table structure ----------

class RenameColumns(OpBase):
    """Rename columns. Later steps use the new names."""
    op: Literal["rename_columns"] = "rename_columns"
    pairs: list[ValuePair]

    def columns_read(self):
        return [p.from_ for p in self.pairs]

    def run(self, df):
        return Outcome(df.rename(columns={p.from_: p.to for p in self.pairs}))

    def code(self):
        return f"df = df.rename(columns={ {p.from_: p.to for p in self.pairs}!r})"

    def describe(self):
        return f"rename {len(self.pairs)} columns"


class DropColumns(OpBase):
    """Remove columns entirely."""
    op: Literal["drop_columns"] = "drop_columns"
    columns: list[str]

    def run(self, df):
        return Outcome(df.drop(columns=self.columns))

    def code(self):
        return f"df = df.drop(columns={self.columns!r})"

    def review_note(self, profile=None):
        cols = (profile or {}).get("column_profiles", {})
        not_empty = [c for c in self.columns if not cols.get(c, {}).get("entirely_empty")]
        if not_empty:
            return f"drops columns that contain data: {', '.join(not_empty)}"
        return None

    def describe(self):
        return f"drop columns {', '.join(self.columns)}"


# ---------- text tidying ----------

class StripWhitespace(OpBase):
    """Trim spaces at both ends; optionally collapse repeated inner spaces. All columns if none given."""
    op: Literal["strip_whitespace"] = "strip_whitespace"
    columns: list[str] | None = None
    collapse_internal: bool = True

    def run(self, df):
        df = df.copy()
        for c in self._all_or(df, self.columns):
            df[c] = rt.strip_whitespace(df[c], self.collapse_internal)
        return Outcome(df)

    def code(self):
        cols = "df.columns" if not self.columns else repr(self.columns)
        return (f"for c in {cols}:\n"
                f"    df[c] = strip_whitespace(df[c], collapse_internal={self.collapse_internal})")

    def describe(self):
        return "trim whitespace" + (f" in {', '.join(self.columns)}" if self.columns else "")


class StandardiseMissing(OpBase):
    """Turn placeholder text like 'NA', '-', 'null' into real missing values. All columns if none given."""
    op: Literal["standardise_missing"] = "standardise_missing"
    columns: list[str] | None = None
    tokens: list[str] = Field(default_factory=lambda: list(rt.DEFAULT_MISSING_TOKENS))

    def run(self, df):
        df = df.copy()
        for c in self._all_or(df, self.columns):
            df[c] = rt.standardise_missing(df[c], self.tokens)
        return Outcome(df)

    def code(self):
        cols = "df.columns" if not self.columns else repr(self.columns)
        return (f"for c in {cols}:\n"
                f"    df[c] = standardise_missing(df[c], {self.tokens!r})")

    def describe(self):
        return "mark placeholders as missing"


class ChangeCase(OpBase):
    """Change letter case: lower, upper or title."""
    op: Literal["change_case"] = "change_case"
    columns: list[str]
    case: Literal["lower", "upper", "title"]

    def run(self, df):
        df = df.copy()
        for c in self.columns:
            df[c] = rt.change_case(df[c], self.case)
        return Outcome(df)

    def code(self):
        return (f"for c in {self.columns!r}:\n"
                f"    df[c] = change_case(df[c], {self.case!r})")

    def describe(self):
        return f"{self.case} case {', '.join(self.columns)}"


class MapValues(OpBase):
    """Replace values with a canonical spelling, e.g. Madras -> Chennai. Unlisted values are kept."""
    op: Literal["map_values"] = "map_values"
    column: str
    pairs: list[ValuePair]
    case_insensitive: bool = True

    def run(self, df):
        df = df.copy()
        df[self.column] = rt.map_values(df[self.column], [(p.from_, p.to) for p in self.pairs],
                                        self.case_insensitive)
        return Outcome(df)

    def code(self):
        pairs = [(p.from_, p.to) for p in self.pairs]
        return (f"df[{self.column!r}] = map_values(df[{self.column!r}], {pairs!r}, "
                f"case_insensitive={self.case_insensitive})")

    def risky_pairs(self) -> list[int]:
        """Pairs that merge different words, not just case or spacing variants."""
        return [i for i, p in enumerate(self.pairs) if _norm(p.from_) != _norm(p.to)]

    def review_note(self, profile=None):
        risky = self.risky_pairs()
        if risky:
            return f"merges {len(risky)} different spellings in {self.column}"
        return None

    def describe(self):
        merges = sum(p.from_ != p.to for p in self.pairs)
        return f"standardise {merges} spellings in {self.column}" if merges else \
            f"standardise case and spacing in {self.column}"


class RegexReplace(OpBase):
    """Regular-expression find and replace inside one column."""
    op: Literal["regex_replace"] = "regex_replace"
    column: str
    pattern: str
    replacement: str = ""

    def run(self, df):
        df = df.copy()
        df[self.column] = rt.regex_replace(df[self.column], self.pattern, self.replacement)
        return Outcome(df)

    def code(self):
        return (f"df[{self.column!r}] = regex_replace(df[{self.column!r}], "
                f"{self.pattern!r}, {self.replacement!r})")

    def review_note(self, profile=None):
        return f"custom pattern {self.pattern!r} in {self.column}"

    def describe(self):
        return f"replace /{self.pattern}/ in {self.column}"


# ---------- typed parsing ----------

class ParseNumbers(OpBase):
    """Turn text like '₹1,200.50', 'Rs. 300' or '(45)' into numbers."""
    op: Literal["parse_numbers"] = "parse_numbers"
    column: str
    decimal: str = "."
    thousands: str = ","
    integer: bool = False
    percent: bool = False

    def run(self, df):
        df = df.copy()
        df[self.column], failed = rt.parse_numbers(df[self.column], self.decimal, self.thousands,
                                                   self.integer, self.percent)
        return Outcome(df, {self.column: failed}, "not a number")

    def code(self):
        return (f"df[{self.column!r}], _ = parse_numbers(df[{self.column!r}], {self.decimal!r}, "
                f"{self.thousands!r}, integer={self.integer}, percent={self.percent})")

    def describe(self):
        return f"parse numbers in {self.column}"


class ParseDates(OpBase):
    """Parse dates written in mixed formats and write them in one format."""
    op: Literal["parse_dates"] = "parse_dates"
    column: str
    formats: list[str] = Field(default_factory=list,
                               description="strptime formats to try after ISO 8601, e.g. %d/%m/%Y")
    dayfirst: bool = True
    output_format: str = Field("auto", description="'auto' = %Y-%m-%d, plus time if any value has one")

    def run(self, df):
        df = df.copy()
        df[self.column], failed = rt.parse_dates(df[self.column], self.formats, self.dayfirst,
                                                 self.output_format)
        return Outcome(df, {self.column: failed}, "not a date")

    def code(self):
        return (f"df[{self.column!r}], _ = parse_dates(df[{self.column!r}], {self.formats!r}, "
                f"dayfirst={self.dayfirst}, output_format={self.output_format!r})")

    def review_note(self, profile=None):
        p = (profile or {}).get("column_profiles", {}).get(self.column, {})
        if p.get("ambiguous_day_month") and not (p.get("day_first_evidence") or p.get("month_first_evidence")):
            order = "day/month" if self.dayfirst else "month/day"
            return (f"{p['ambiguous_day_month']} dates in {self.column} could be day/month or "
                    f"month/day and nothing in the data settles it; reading them as {order}")
        return None

    def describe(self):
        return f"parse dates in {self.column}"


class NormalisePhone(OpBase):
    """Format phone numbers as E.164 (+919876543210). default_region is a country code like IN or US."""
    op: Literal["normalise_phone"] = "normalise_phone"
    column: str
    default_region: str | None = None
    strict: bool = False

    def run(self, df):
        df = df.copy()
        df[self.column], failed = rt.normalise_phone(df[self.column], self.default_region, self.strict)
        return Outcome(df, {self.column: failed}, "not a valid phone number")

    def code(self):
        return (f"df[{self.column!r}], _ = normalise_phone(df[{self.column!r}], "
                f"{self.default_region!r}, strict={self.strict})")

    def describe(self):
        return f"format phone numbers in {self.column}"


class ParseBooleans(OpBase):
    """Turn yes/no style text into true/false."""
    op: Literal["parse_booleans"] = "parse_booleans"
    column: str
    true_values: list[str] = Field(default_factory=lambda: ["true", "yes", "y", "1"])
    false_values: list[str] = Field(default_factory=lambda: ["false", "no", "n", "0"])

    def run(self, df):
        df = df.copy()
        df[self.column], failed = rt.parse_booleans(df[self.column], self.true_values, self.false_values)
        return Outcome(df, {self.column: failed}, "not yes/no")

    def code(self):
        return (f"df[{self.column!r}], _ = parse_booleans(df[{self.column!r}], "
                f"{self.true_values!r}, {self.false_values!r})")

    def describe(self):
        return f"parse yes/no in {self.column}"


# ---------- value fixes ----------

class ScaleWhere(OpBase):
    """Multiply numbers in a range by a factor, e.g. amounts entered in paise: factor 0.01."""
    op: Literal["scale_where"] = "scale_where"
    column: str
    factor: float
    greater_than: float | None = None
    less_than: float | None = None

    def run(self, df):
        df = df.copy()
        df[self.column], hit = rt.scale_where(df[self.column], self.factor, self.greater_than, self.less_than)
        return Outcome(df, flagged={self.column: hit})

    def code(self):
        return (f"df[{self.column!r}], _ = scale_where(df[{self.column!r}], {self.factor!r}, "
                f"greater_than={self.greater_than!r}, less_than={self.less_than!r})")

    def review_note(self, profile=None):
        return f"changes values in {self.column} (x{self.factor})"

    def describe(self):
        return f"scale some values in {self.column}"


class FillMissing(OpBase):
    """Fill missing values in a column with a fixed value."""
    op: Literal["fill_missing"] = "fill_missing"
    column: str
    value: str | float | int | bool

    def run(self, df):
        df = df.copy()
        df[self.column] = rt.fill_missing(df[self.column], self.value)
        return Outcome(df)

    def code(self):
        return f"df[{self.column!r}] = fill_missing(df[{self.column!r}], {self.value!r})"

    def review_note(self, profile=None):
        return f"fills missing {self.column} with {self.value!r}"

    def describe(self):
        return f"fill missing {self.column}"


class FlagOutliers(OpBase):
    """Report unusually large or small numbers without changing them."""
    op: Literal["flag_outliers"] = "flag_outliers"
    column: str
    k: float = 3.0

    def run(self, df):
        return Outcome(df, flagged={self.column: rt.outlier_mask(df[self.column], self.k)})

    def code(self):
        return f"# flag_outliers({self.column!r}): reported only, no change"

    def describe(self):
        return f"flag outliers in {self.column}"


# ---------- rows ----------

class DropDuplicateRows(OpBase):
    """Remove repeated rows. With subset, rows count as repeats when those columns match."""
    op: Literal["drop_duplicate_rows"] = "drop_duplicate_rows"
    subset: list[str] | None = None
    keep: Literal["first", "last"] = "first"

    def columns_read(self):
        return list(self.subset or [])

    def run(self, df):
        dup = df.duplicated(subset=self.subset, keep=self.keep)
        return Outcome(df[~dup], dropped=df[dup], problem="duplicate row")

    def code(self):
        return f"df = df.drop_duplicates(subset={self.subset!r}, keep={self.keep!r})"

    def review_note(self, profile=None):
        if self.subset:
            return (f"drops rows that repeat {', '.join(self.subset)} even when other "
                    f"columns differ")
        return None

    def describe(self):
        return "drop duplicate rows" + (f" by {', '.join(self.subset)}" if self.subset else "")


class DropRowsWhereMissing(OpBase):
    """Remove rows where any of these columns is missing."""
    op: Literal["drop_rows_where_missing"] = "drop_rows_where_missing"
    columns: list[str]

    def run(self, df):
        miss = df[self.columns].isna().any(axis=1)
        return Outcome(df[~miss], dropped=df[miss], problem=f"missing {', '.join(self.columns)}")

    def code(self):
        return f"df = df.dropna(subset={self.columns!r})"

    def review_note(self, profile=None):
        return f"drops rows with no {', '.join(self.columns)}"

    def describe(self):
        return f"drop rows missing {', '.join(self.columns)}"


class DropEmptyRows(OpBase):
    """Remove rows where every value is missing."""
    op: Literal["drop_empty_rows"] = "drop_empty_rows"

    def run(self, df):
        empty = df.isna().all(axis=1)
        return Outcome(df[~empty], dropped=df[empty], problem="empty row")

    def code(self):
        return "df = df.dropna(how='all')"

    def describe(self):
        return "drop empty rows"


OP_CLASSES = [
    RenameColumns, DropColumns, StripWhitespace, StandardiseMissing, ChangeCase, MapValues,
    RegexReplace, ParseNumbers, ParseDates, NormalisePhone, ParseBooleans, ScaleWhere,
    FillMissing, FlagOutliers, DropDuplicateRows, DropRowsWhereMissing, DropEmptyRows,
]

AnyOp = Annotated[Union[tuple(OP_CLASSES)], Field(discriminator="op")]


def catalogue() -> str:
    """Plain-text list of operations and their arguments, for the LLM prompt."""
    lines = []
    for cls in OP_CLASSES:
        name = cls.model_fields["op"].default
        args = []
        for fname, f in cls.model_fields.items():
            if fname in ("op", "reason"):
                continue
            ann = str(f.annotation).replace("typing.", "").replace("csv_cleaning_agent.ops.", "")
            ann = ann.replace("<class '", "").replace("'>", "")
            req = "" if f.is_required() else f" = {f.get_default(call_default_factory=True)!r}"
            alias = f.alias or fname
            args.append(f"{alias}: {ann}{req}")
        lines.append(f"- {name}({', '.join(args)}): {cls.__doc__.strip()}")
    lines.append("  ValuePair is an object {\"from\": str, \"to\": str}.")
    return "\n".join(lines)
