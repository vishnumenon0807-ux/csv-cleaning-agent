"""Write the outputs of a cleaning run: cleaned table, recipe, report, issues, rejected rows."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .engine import CleanResult, write_table
from .recipe import Recipe
from .validation import Check


def _cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def markdown_report(source: dict, recipe: Recipe, result: CleanResult, checks: list[Check],
                    planner: str, review_log: list[dict], notes: list[str]) -> str:
    s = result.summary()
    lines = [
        "# Cleaning report",
        "",
        f"File: `{source.get('path', '')}`  ",
        f"Run: {datetime.now():%Y-%m-%d %H:%M}  ",
        f"Planner: {planner}",
        "",
        "## Summary",
        "",
        f"- Rows in: {s['rows_in']}, rows out: {s['rows_out']}, rows rejected: {s['rows_rejected']}",
        f"- Values that could not be converted: {s['cells_with_issues']} (see the issues file)",
        f"- Values flagged for a look: {s['cells_flagged']}",
    ]
    failed = [c for c in checks if not c.passed]
    lines.append(f"- Checks: {sum(c.passed for c in checks)} passed, "
                 f"{sum(1 for c in failed if c.severity == 'error')} failed, "
                 f"{sum(1 for c in failed if c.severity == 'warning')} warnings")
    load_bits = [f"encoding {source.get('encoding')}" if source.get("encoding") else "",
                 f"delimiter {source.get('delimiter')!r}" if source.get("delimiter") else "",
                 f"{source.get('bad_lines')} malformed lines skipped" if source.get("bad_lines") else "",
                 (f"{len(source['preamble'])} title line{'s' if len(source['preamble']) != 1 else ''} skipped"
                  if source.get("preamble") else "")]
    if any(load_bits):
        lines.append("- Read with " + ", ".join(b for b in load_bits if b))
    for n in notes + result.warnings:
        lines.append(f"- Note: {n}")

    lines += ["", "## Steps", "", "| # | Step | Why | Changed | Failed | Dropped | Flagged |",
              "|---|------|-----|---------|--------|---------|---------|"]
    for st in result.steps:
        status = f" (error: {st.error})" if st.error else f" (skipped: {st.skipped})" if st.skipped else ""
        lines.append(f"| {st.step} | {_cell(st.description + status)} | {_cell(st.reason)} | "
                     f"{st.cells_changed} | {st.failures} | {st.rows_dropped} | {st.flagged} |")

    lines += ["", "## Checks", ""]
    for c in checks:
        mark = "pass" if c.passed else ("FAIL" if c.severity == "error" else "warn")
        lines.append(f"- [{mark}] {c.name}: {c.detail}")
    if not checks:
        lines.append("- (none)")

    if review_log:
        lines += ["", "## Review decisions", ""]
        for r in review_log:
            lines.append(f"- step {r['step']} {r['op']}: {r['decision']}")

    if len(result.issues):
        lines += ["", "## Issues by column", ""]
        counts = result.issues.groupby(["column", "problem"]).size().reset_index(name="n")
        for _, row in counts.iterrows():
            lines.append(f"- {row['column']}: {row['n']} {row['problem']}")
    return "\n".join(lines) + "\n"


def save_outputs(out_dir: str | Path, stem: str, recipe: Recipe, result: CleanResult,
                 checks: list[Check], source: dict, planner: str, review_log: list[dict],
                 notes: list[str], fmt: str = "csv") -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "cleaned": write_table(result.df, out / f"{stem}.cleaned.{fmt}"),
        "recipe": out / f"{stem}.recipe.yaml",
        "report": out / f"{stem}.report.md",
        "report_json": out / f"{stem}.report.json",
    }
    recipe.save(paths["recipe"])
    paths["report"].write_text(markdown_report(source, recipe, result, checks, planner, review_log, notes),
                               encoding="utf-8")
    paths["report_json"].write_text(json.dumps({
        "source": source, "planner": planner, "summary": result.summary(),
        "checks": [c.to_dict() for c in checks], "review": review_log, "notes": notes,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if len(result.issues):
        paths["issues"] = write_table(result.issues, out / f"{stem}.issues.csv")
    if len(result.rejected):
        paths["rejected"] = write_table(result.rejected, out / f"{stem}.rejected.csv")
    return {k: str(v) for k, v in paths.items()}
