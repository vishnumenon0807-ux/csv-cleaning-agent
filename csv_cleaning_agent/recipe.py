"""Recipes: an ordered list of operations plus checks the result must pass.

A recipe is plain YAML so a person can read it, edit it, review it in a pull
request, and run it again on next month's file with no LLM involved.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal, Union

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .ops import AnyOp


class ExpectBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def check(self, df: pd.DataFrame) -> tuple[bool, str, pd.Series | None]:
        """Return (passed, detail, mask of offending rows)."""
        raise NotImplementedError


class ExpectNotNull(ExpectBase):
    """Column has no missing values."""
    expect: Literal["not_null"] = "not_null"
    column: str

    def check(self, df):
        bad = df[self.column].isna()
        return not bad.any(), f"{int(bad.sum())} missing", bad


class ExpectUnique(ExpectBase):
    """These columns together identify each row."""
    expect: Literal["unique"] = "unique"
    columns: list[str]

    def check(self, df):
        sub = df[self.columns]
        bad = sub.duplicated(keep=False) & sub.notna().all(axis=1)
        return not bad.any(), f"{int(bad.sum())} rows share a value", bad


class ExpectType(ExpectBase):
    """Every non-missing value has this type."""
    expect: Literal["type"] = "type"
    column: str
    type: Literal["number", "integer", "date", "datetime", "boolean", "text"]

    def check(self, df):
        s = df[self.column]
        present = s.notna()
        if self.type in ("number", "integer"):
            nums = pd.to_numeric(s, errors="coerce")
            ok = nums.notna()
            if self.type == "integer":
                ok &= nums % 1 == 0
        elif self.type in ("date", "datetime"):
            # ISO 8601 date or date-time: what parse_dates writes.
            ok = s.astype("string").str.fullmatch(
                r"\d{4}-\d{2}-\d{2}( \d{2}:\d{2}(:\d{2})?)?").fillna(False).astype(bool)
            ok &= pd.to_datetime(s.astype("string"), format="ISO8601", errors="coerce").notna()
        elif self.type == "boolean":
            ok = s.isin([True, False])
        else:
            ok = s.map(lambda v: isinstance(v, str))
        bad = present & ~ok.fillna(False).astype(bool)
        return not bad.any(), f"{int(bad.sum())} values are not {self.type}", bad


class ExpectAllowedValues(ExpectBase):
    """Every non-missing value is one of these."""
    expect: Literal["allowed_values"] = "allowed_values"
    column: str
    values: list[str]

    def check(self, df):
        s = df[self.column]
        bad = s.notna() & ~s.astype("string").isin(self.values).fillna(False).astype(bool)
        others = sorted(set(s[bad].astype(str)))[:10]
        return not bad.any(), f"{int(bad.sum())} values outside the list: {others}", bad


class ExpectRange(ExpectBase):
    """Numbers fall within [min, max]."""
    expect: Literal["in_range"] = "in_range"
    column: str
    min: float | None = None
    max: float | None = None

    def check(self, df):
        nums = pd.to_numeric(df[self.column], errors="coerce")
        bad = pd.Series(False, index=df.index)
        if self.min is not None:
            bad |= nums < self.min
        if self.max is not None:
            bad |= nums > self.max
        return not bad.any(), f"{int(bad.sum())} values out of range", bad


class ExpectPattern(ExpectBase):
    """Every non-missing value fully matches a regular expression."""
    expect: Literal["matches"] = "matches"
    column: str
    pattern: str

    def check(self, df):
        s = df[self.column]
        ok = s.astype("string").str.fullmatch(self.pattern).fillna(False).astype(bool)
        bad = s.notna() & ~ok
        return not bad.any(), f"{int(bad.sum())} values don't match {self.pattern}", bad


AnyExpectation = Annotated[
    Union[ExpectNotNull, ExpectUnique, ExpectType, ExpectAllowedValues, ExpectRange, ExpectPattern],
    Field(discriminator="expect"),
]

EXPECTATION_CLASSES = [ExpectNotNull, ExpectUnique, ExpectType, ExpectAllowedValues,
                       ExpectRange, ExpectPattern]


class SourceFormat(BaseModel):
    """How the input file was read; used by exported scripts."""
    model_config = ConfigDict(extra="forbid")
    encoding: str | None = None
    delimiter: str | None = None
    header_row: int = 0
    sheet: str | None = None


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    description: str = ""
    source_columns: list[str] = Field(default_factory=list,
                                      description="Columns the input must have")
    source: SourceFormat = Field(default_factory=SourceFormat)
    ops: list[AnyOp] = Field(default_factory=list)
    expectations: list[AnyExpectation] = Field(default_factory=list)

    # ---- YAML ----
    def to_dict(self) -> dict:
        def dump(m, key):
            d = m.model_dump(by_alias=True, exclude_defaults=True, exclude_none=True)
            return {key: getattr(m, key), **d}
        return {
            "version": self.version,
            **({"description": self.description} if self.description else {}),
            "source_columns": self.source_columns,
            **({"source": src} if (src := self.source.model_dump(exclude_none=True,
                                                                exclude_defaults=True)) else {}),
            "ops": [dump(o, "op") for o in self.ops],
            "expectations": [dump(e, "expect") for e in self.expectations],
        }

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True, width=100)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def from_yaml(cls, text: str) -> "Recipe":
        return cls.model_validate(yaml.safe_load(text) or {})

    @classmethod
    def load(cls, path: str | Path) -> "Recipe":
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"))

    # ---- static checks ----
    def problems(self, columns: list[str]) -> list[str]:
        """Check, without running anything, that every step refers to a column that exists."""
        issues = []
        current = list(columns)
        for i, op in enumerate(self.ops, start=1):
            for c in op.columns_read():
                if c not in current:
                    issues.append(f"step {i} ({op.op}) uses column {c!r}, which does not exist "
                                  f"at that point. Columns then: {current}")
            if op.op == "rename_columns":
                mapping = {p.from_: p.to for p in op.pairs}
                current = [mapping.get(c, c) for c in current]
                dupes = {c for c in current if current.count(c) > 1}
                if dupes:
                    issues.append(f"step {i} renames two columns to the same name: {sorted(dupes)}")
            elif op.op == "drop_columns":
                current = [c for c in current if c not in op.columns]
            if op.op == "regex_replace":
                try:
                    re.compile(op.pattern)
                except re.error as e:
                    issues.append(f"step {i}: invalid regex {op.pattern!r}: {e}")
        for e in self.expectations:
            cols = getattr(e, "columns", None) or [getattr(e, "column")]
            for c in cols:
                if c not in current:
                    issues.append(f"expectation {e.expect} uses column {c!r}, which is not in "
                                  f"the cleaned output {current}")
            if e.expect == "matches":
                try:
                    re.compile(e.pattern)
                except re.error as err:
                    issues.append(f"expectation matches: invalid regex {e.pattern!r}: {err}")
        return issues

    def output_columns(self, columns: list[str]) -> list[str]:
        current = list(columns)
        for op in self.ops:
            if op.op == "rename_columns":
                mapping = {p.from_: p.to for p in op.pairs}
                current = [mapping.get(c, c) for c in current]
            elif op.op == "drop_columns":
                current = [c for c in current if c not in op.columns]
        return current
