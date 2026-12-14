"""Check a cleaned table and turn failures into feedback a planner can act on."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from . import runtime as rt
from .engine import CleanResult, failure_examples
from .profile import SENSITIVE_KINDS, shapes_of
from .recipe import Recipe


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    severity: str = "error"      # "error" can trigger a re-plan; "warning" is reported only
    column: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _original_names(recipe: Recipe) -> dict[str, str]:
    """Map cleaned column names back to the source names used in the profile."""
    back: dict[str, str] = {}
    for op in recipe.ops:
        if op.op == "rename_columns":
            for p in op.pairs:
                back[p.to] = back.get(p.from_, p.from_)
    return back


def _is_private(column: str, recipe: Recipe, profile: dict) -> bool:
    original = _original_names(recipe).get(column, column)
    p = profile.get("column_profiles", {}).get(original, {})
    return bool(p.get("values_hidden")) or p.get("looks_like") in SENSITIVE_KINDS


TYPE_WORDS = {"number": "numbers", "integer": "whole numbers", "date": "dates",
              "datetime": "dates", "boolean": "yes/no values", "text": "text"}


def _label(e, cols: list[str]) -> str:
    c = ", ".join(cols)
    return {
        "not_null": f"{c} has no blanks",
        "unique": f"{c} has no repeats",
        "type": f"{c} is all {TYPE_WORDS.get(getattr(e, 'type', ''), 'the right type')}",
        "allowed_values": f"{c} only has expected values",
        "in_range": f"{c} is within range",
        "matches": f"{c} matches the expected format",
    }.get(e.expect, f"{e.expect} {c}")


def validate(recipe: Recipe, result: CleanResult, profile: dict,
             failure_threshold: float = 0.02) -> list[Check]:
    checks: list[Check] = []

    for s in result.steps:
        if s.error:
            checks.append(Check(f"step {s.step} {s.op}", False, f"crashed: {s.error}"))
        elif s.skipped:
            checks.append(Check(f"step {s.step} {s.op}", False, f"skipped: {s.skipped}", "warning"))
        elif s.failures:
            too_many = s.failure_rate > failure_threshold
            checks.append(Check(
                f"step {s.step} {s.op}", not too_many,
                f"{s.failures} values ({s.failure_rate:.1%}) could not be converted and are now "
                f"missing; originals are in the issues file",
                "error" if too_many else "warning",
                getattr(recipe.ops[s.step - 1], "column", None)))

    for e in recipe.expectations:
        cols = getattr(e, "columns", None) or [getattr(e, "column")]
        absent = [c for c in cols if c not in result.df.columns]
        label = _label(e, cols)
        if absent:
            checks.append(Check(label, False, f"column not in output: {absent}", column=cols[0]))
            continue
        passed, detail, _ = e.check(result.df)
        if passed:
            detail = "ok"
        elif _is_private(cols[0], recipe, profile) and e.expect == "allowed_values":
            detail = detail.split(":")[0]  # don't echo personal values
        checks.append(Check(label, passed, detail, column=cols[0]))

    tokens = {t for t in rt.DEFAULT_MISSING_TOKENS if t}
    for c in result.df.columns:
        s = result.df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        text = s.dropna().astype(str)
        left = int(text.str.strip().str.lower().isin(tokens).sum())
        if left:
            checks.append(Check(f"placeholders in {c}", False,
                                f"{left} values still look like missing-value placeholders",
                                "warning", c))
        padded = int((text != text.str.strip()).sum())
        if padded:
            checks.append(Check(f"whitespace in {c}", False, f"{padded} values have extra spaces",
                                "warning", c))
    return checks


def errors(checks: list[Check]) -> list[Check]:
    return [c for c in checks if not c.passed and c.severity == "error"]


def feedback(checks: list[Check], result: CleanResult, recipe: Recipe, profile: dict) -> list[str]:
    """Plain-language problems for the planner. Personal-data values are shown as formats only."""
    lines = []
    for c in errors(checks):
        line = f"{c.name}: {c.detail}"
        if c.name.startswith("step "):
            step = int(c.name.split()[1])
            examples = failure_examples(result, step)
            if examples and c.column and _is_private(c.column, recipe, profile):
                examples = sorted(set(shapes_of(pd.Series(examples)).tolist()))
                line += f". Formats that failed: {examples}"
            elif examples:
                line += f". Values that failed: {examples}"
        lines.append(line)
    return lines
