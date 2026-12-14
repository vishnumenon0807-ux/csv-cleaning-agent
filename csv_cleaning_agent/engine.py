"""Apply a recipe to a table. No LLM involved: same recipe + same input = same output.

Nothing disappears silently. Every value an operation could not parse goes to
the issues table with its row number and original text, and every dropped row
goes to the rejected table with the reason.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from .recipe import Recipe


class SchemaError(ValueError):
    """The input file does not have the columns the recipe was written for."""


@dataclass
class StepReport:
    step: int
    op: str
    description: str
    reason: str = ""
    cells_changed: int = 0
    rows_dropped: int = 0
    failures: int = 0
    failure_rate: float = 0.0     # failures / non-missing values the step looked at
    flagged: int = 0
    seconds: float = 0.0
    error: str | None = None
    skipped: str | None = None


@dataclass
class CleanResult:
    df: pd.DataFrame
    steps: list[StepReport]
    issues: pd.DataFrame          # row, column, value, problem, step
    rejected: pd.DataFrame        # row, reason, step, then the row's values
    warnings: list[str] = field(default_factory=list)
    rows_in: int = 0
    source_rows: list[int] = field(default_factory=list)   # 1-based source row of each output row

    @property
    def rows_out(self) -> int:
        return len(self.df)

    def summary(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_rejected": len(self.rejected),
            "cells_with_issues": int((self.issues["problem"] != "flagged").sum()) if len(self.issues) else 0,
            "cells_flagged": int((self.issues["problem"] == "flagged").sum()) if len(self.issues) else 0,
            "steps": [asdict(s) for s in self.steps],
            "warnings": self.warnings,
        }


def _changed(before: pd.Series, after: pd.Series) -> int:
    b = before.astype(object).where(before.notna(), None).to_numpy()
    a = after.astype(object).where(after.notna(), None).to_numpy()
    return int((~(b == a)).sum()) if len(a) else 0


def check_columns(recipe: Recipe, columns: list[str]) -> tuple[list[str], list[str]]:
    """Return (missing, extra) compared with the columns the recipe expects."""
    if not recipe.source_columns:
        return [], []
    missing = [c for c in recipe.source_columns if c not in columns]
    extra = [c for c in columns if c not in recipe.source_columns]
    return missing, extra


def apply_recipe(recipe: Recipe, df: pd.DataFrame, allow_missing_columns: bool = False) -> CleanResult:
    missing, extra = check_columns(recipe, list(df.columns))
    warnings: list[str] = []
    if missing and not allow_missing_columns:
        raise SchemaError(f"input is missing columns the recipe needs: {missing}. "
                          f"Columns found: {list(df.columns)}")
    if missing:
        warnings.append(f"input is missing columns {missing}; steps that use them were skipped")
    if extra:
        warnings.append(f"input has columns the recipe does not know: {extra}; they pass through unchanged")

    df = df.copy()
    df.index = pd.RangeIndex(1, len(df) + 1, name="row")   # 1-based data row numbers
    rows_in = len(df)
    issues: list[pd.DataFrame] = []
    rejected: list[pd.DataFrame] = []
    steps: list[StepReport] = []

    for i, op in enumerate(recipe.ops, start=1):
        report = StepReport(step=i, op=op.op, description=op.describe(), reason=op.reason)
        steps.append(report)
        absent = [c for c in op.columns_read() if c not in df.columns]
        if absent:
            report.skipped = f"columns not found: {absent}"
            continue

        started = time.perf_counter()
        try:
            out = op.run(df)
        except Exception as e:  # one bad step should not lose the whole run
            report.error = f"{type(e).__name__}: {e}"
            continue
        report.seconds = round(time.perf_counter() - started, 3)
        new = out.df

        # Cells changed, on rows and columns that exist both before and after.
        if op.op != "rename_columns":
            common = [c for c in new.columns if c in df.columns]
            kept = df.loc[new.index, common]
            report.cells_changed = sum(_changed(kept[c], new[c]) for c in common)

        for col, mask in out.failures.items():
            mask = mask.reindex(df.index, fill_value=False).astype(bool)
            n_fail = int(mask.sum())
            report.failures += n_fail
            looked_at = int(df[col].notna().sum())
            report.failure_rate = round(n_fail / looked_at, 4) if looked_at else 0.0
            if n_fail:
                issues.append(pd.DataFrame({"row": df.index[mask], "column": col,
                                            "value": df.loc[mask, col].astype(str).to_numpy(),
                                            "problem": out.problem, "step": i}))

        for col, mask in out.flagged.items():
            mask = mask.reindex(df.index, fill_value=False).fillna(False).astype(bool)
            report.flagged += int(mask.sum())
            if mask.any():
                issues.append(pd.DataFrame({"row": df.index[mask], "column": col,
                                            "value": df.loc[mask, col].astype(str).to_numpy(),
                                            "problem": "flagged", "step": i,
                                            "note": op.describe()}))

        if out.dropped is not None and len(out.dropped):
            report.rows_dropped = len(out.dropped)
            dropped = out.dropped.copy()
            dropped.insert(0, "step", i)
            dropped.insert(0, "reason", out.problem or op.describe())
            rejected.append(dropped.reset_index())

        df = new

    issue_cols = ["row", "column", "value", "problem", "step", "note"]
    issues_df = (pd.concat(issues, ignore_index=True) if issues
                 else pd.DataFrame(columns=issue_cols)).reindex(columns=issue_cols)
    rejected_df = pd.concat(rejected, ignore_index=True) if rejected else pd.DataFrame(
        columns=["row", "reason", "step"])
    return CleanResult(df.reset_index(drop=True), steps, issues_df, rejected_df, warnings, rows_in,
                       [int(i) for i in df.index])


def write_table(df: pd.DataFrame, path: str | Path, encoding: str = "utf-8") -> Path:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False, encoding=encoding)
    return path


def failure_examples(result: CleanResult, step: int, limit: int = 8) -> list[str]:
    iss = result.issues
    if not len(iss):
        return []
    sub = iss[(iss["step"] == step) & (iss["problem"] != "flagged")]
    return list(dict.fromkeys(sub["value"].tolist()))[:limit]


__all__ = ["apply_recipe", "CleanResult", "StepReport", "SchemaError", "write_table", "check_columns",
           "failure_examples"]
