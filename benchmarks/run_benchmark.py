"""Measure cleaning accuracy against a known answer.

Generates clean orders, corrupts them (data/make_messy.py), cleans the messy file,
and compares every cell with the original. Cells that the corruption replaced with
'NA', '-' and so on cannot be recovered by anyone, so they are left out of the score.

Usage:
    python benchmarks/run_benchmark.py                          # rule planner
    python benchmarks/run_benchmark.py --llm openai:gpt-4.1-mini
    python benchmarks/run_benchmark.py --rows 100000            # speed check
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from csv_cleaning_agent import sample_data as make_messy  # noqa: E402

from csv_cleaning_agent.agent import CleaningAgent  # noqa: E402
from csv_cleaning_agent.planners import LLMPlanner, RulePlanner  # noqa: E402

TRUTH_COLS = ["order_id", "customer_name", "city", "order_date", "amount_inr", "phone", "status"]


def canonical_truth(clean: pd.DataFrame) -> pd.DataFrame:
    t = clean.copy()
    t["order_id"] = t["order_id"].astype(str)
    t["order_date"] = pd.to_datetime(t["order_date"]).dt.strftime("%Y-%m-%d")
    t["amount_inr"] = t["amount_inr"].round(2)
    t["phone"] = "+91" + t["phone"]
    return t.set_index("order_id")


def score(cleaned: pd.DataFrame, truth: pd.DataFrame, messy: pd.DataFrame) -> pd.DataFrame:
    cleaned = cleaned.copy()
    cleaned.columns = TRUTH_COLS[:len(cleaned.columns)]      # same column order as the source
    cleaned["order_id"] = cleaned["order_id"].astype(str)
    cleaned = cleaned.drop_duplicates("order_id").set_index("order_id")
    messy = messy.copy()
    messy.columns = TRUTH_COLS
    messy = messy.drop_duplicates("order_id").set_index("order_id")
    nulls = {t.lower() for t in make_messy.NULL_TOKENS}

    rows = []
    for col in TRUTH_COLS[1:]:
        recoverable = ~messy[col].reindex(truth.index).str.strip().str.lower().isin(nulls)
        want = truth.loc[recoverable, col]
        got = cleaned[col].reindex(want.index)
        if col == "amount_inr":
            ok = (pd.to_numeric(got, errors="coerce").round(2) - want).abs() < 0.005
        else:
            ok = got.astype(str) == want.astype(str)
        wrong = want.index[~ok.to_numpy()]
        rows.append({"column": col, "cells": len(want), "correct": int(ok.sum()),
                     "accuracy": f"{ok.mean():.1%}",
                     "example_wrong": (f"'{cleaned[col].get(wrong[0])}' should be '{want[wrong[0]]}'"
                                       if len(wrong) else "")})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--llm", help="provider:model for the LLM planner")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clean = make_messy.make_clean(args.rows, rng)
    messy = make_messy.make_messy(clean, rng)
    work = Path(tempfile.mkdtemp())
    path = work / "orders_messy.csv"
    messy.to_csv(path, index=False)

    planner = LLMPlanner(args.llm, region="IN") if args.llm else RulePlanner(region="IN")
    agent = CleaningAgent(planner)
    started = time.perf_counter()
    status = agent.start(path, auto_approve=True)
    seconds = time.perf_counter() - started
    result = agent.result(status.thread_id)

    print(f"planner: {planner.name}{' (' + args.llm + ')' if args.llm else ''}")
    print(f"rows: {len(messy)} messy -> {result.rows_out} cleaned "
          f"(answer: {len(clean)}), {seconds:.1f}s")
    print(f"checks: {sum(c.passed for c in status.checks)} of {len(status.checks)} passed")
    table = score(result.df, canonical_truth(clean), messy)
    print(table.to_string(index=False))
    total = table["correct"].sum() / table["cells"].sum()
    print(f"\noverall: {total:.1%} of recoverable cells correct")


if __name__ == "__main__":
    main()
