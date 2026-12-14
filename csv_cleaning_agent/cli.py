"""csv-clean: command line interface.

    csv-clean run orders.csv --region IN             profile, plan, review, clean, check
    csv-clean run orders.csv --llm openai:gpt-4.1-mini
    csv-clean apply orders.recipe.yaml march.csv     re-run a saved recipe, no LLM
    csv-clean plan orders.csv -o recipe.yaml         write a recipe to edit by hand
    csv-clean profile orders.csv                     just the profile
    csv-clean export-script recipe.yaml -o clean.py  standalone pandas script
    csv-clean web                                    website (FastAPI) at http://127.0.0.1:8000
    csv-clean ui                                     simpler Streamlit interface
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _planner(args):
    from .planners import LLMPlanner, RulePlanner
    if getattr(args, "llm", None):
        return LLMPlanner(args.llm, region=args.region)
    return RulePlanner(region=args.region)


def _hide(args) -> set[str]:
    return {c.strip() for c in (args.hide or "").split(",") if c.strip()}


def _ask_review(items: list[dict]) -> dict:
    """Ask about each step that needs a person. Returns a decision for agent.resume()."""
    print("\nSome steps change data in ways a person should confirm.\n")
    steps: dict = {}
    for it in items:
        print(f"Step {it['step']}: {it['description']}")
        if it.get("reason"):
            print(f"  Why: {it['reason']}")
        print(f"  Check: {it['note']}")
        risky = [p for p in it.get("pairs", []) if p["needs_review"]]
        for n, p in enumerate(risky, start=1):
            print(f"    {n}. {p['from']!r} -> {p['to']!r}")
        if risky:
            prompt = "  Enter = accept all, r = reject step, or numbers to reject (e.g. 2,4): "
        else:
            prompt = "  Enter = accept, r = reject: "
        answer = input(prompt).strip().lower()
        if answer == "r":
            steps[it["step"]] = "reject"
        elif answer and risky:
            chosen = {int(x) for x in answer.replace(" ", "").split(",") if x.isdigit()}
            steps[it["step"]] = {"reject_pairs": [risky[n - 1]["index"] for n in chosen
                                                  if 1 <= n <= len(risky)]}
        print()
    return {"steps": steps}


def cmd_run(args) -> int:
    from .agent import CleaningAgent

    agent = CleaningAgent(_planner(args), private=not args.show_values, hide_columns=_hide(args),
                          max_attempts=args.max_attempts)
    print(f"Cleaning {args.file} with the {agent.planner.name} planner...")
    status = agent.start(args.file, sheet=args.sheet, auto_approve=args.yes)
    while status.status == "needs_review":
        if not sys.stdin.isatty():
            print("Review needed but no terminal to ask in. Re-run with --yes to accept all "
                  "steps, or use `csv-clean plan` and edit the recipe.", file=sys.stderr)
            for it in status.review_items:
                print(f"  step {it['step']}: {it['note']}", file=sys.stderr)
            return 2
        status = agent.resume(status.thread_id, _ask_review(status.review_items))

    out_dir = Path(args.out_dir or Path(args.file).parent / "cleaned")
    paths = agent.save(status, out_dir, fmt=args.format)
    result = agent.result(status.thread_id)
    failed = [c for c in status.checks if not c.passed and c.severity == "error"]
    print(f"\nRows: {result.rows_in} in, {result.rows_out} out, {len(result.rejected)} rejected.")
    print(f"Checks: {len(status.checks) - len(failed)} of {len(status.checks)} passed. "
          f"{status.state.get('done_reason', '')}")
    for n in status.state.get("notes", []):
        print(f"Note: {n}")
    print("\nWrote:")
    for kind, p in paths.items():
        print(f"  {kind:12} {p}")
    print(f"\nNext time, skip planning: csv-clean apply {paths['recipe']} <new file>")
    return 1 if (failed and args.strict) else 0


def cmd_apply(args) -> int:
    from .engine import SchemaError, apply_recipe
    from .io import load_table
    from .recipe import Recipe
    from .report import save_outputs
    from .validation import validate

    recipe = Recipe.load(args.recipe)
    loaded = load_table(args.file, sheet=args.sheet or recipe.source.sheet, sample_rows=10 ** 12)
    try:
        result = apply_recipe(recipe, loaded.df, allow_missing_columns=args.allow_missing_columns)
    except SchemaError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    checks = validate(recipe, result, {"column_profiles": {}})
    out_dir = Path(args.out_dir or Path(args.file).parent / "cleaned")
    paths = save_outputs(out_dir, Path(args.file).stem, recipe, result, checks,
                         loaded.info.to_dict(), "saved recipe", [], [], args.format)
    failed = [c for c in checks if not c.passed and c.severity == "error"]
    print(f"Rows: {result.rows_in} in, {result.rows_out} out, {len(result.rejected)} rejected. "
          f"Checks: {len(checks) - len(failed)} of {len(checks)} passed.")
    for w in result.warnings:
        print(f"Warning: {w}")
    for c in failed:
        print(f"FAIL {c.name}: {c.detail}")
    print("Wrote:")
    for kind, p in paths.items():
        print(f"  {kind:12} {p}")
    return 1 if (failed and args.strict) else 0


def cmd_plan(args) -> int:
    from .io import load_table
    from .profile import profile

    loaded = load_table(args.file, sheet=args.sheet)
    prof = profile(loaded, private=not args.show_values, hide_columns=_hide(args))
    recipe = _planner(args).plan(prof)
    problems = recipe.problems(list(prof["column_profiles"]))
    out = Path(args.output or Path(args.file).with_suffix(".recipe.yaml"))
    recipe.save(out)
    print(f"Wrote {out} ({len(recipe.ops)} steps, {len(recipe.expectations)} checks). "
          f"Edit it, then: csv-clean apply {out} {args.file}")
    for p in problems:
        print(f"Warning: {p}")
    return 0


def cmd_profile(args) -> int:
    from .profile import main as profile_main
    argv = [args.file] + (["--sheet", args.sheet] if args.sheet else [])
    argv += ["--show-values"] if args.show_values else []
    argv += ["--hide", args.hide] if args.hide else []
    argv += ["--out", args.output] if args.output else []
    profile_main(argv)
    return 0


def cmd_export(args) -> int:
    from .export import recipe_to_script
    from .recipe import Recipe

    out = Path(args.output or "clean.py")
    out.write_text(recipe_to_script(Recipe.load(args.recipe), out.name), encoding="utf-8")
    print(f"Wrote {out}. Run it with: python {out} input.csv output.csv")
    return 0


def cmd_ui(args) -> int:
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        print("The web UI needs Streamlit: pip install 'csv-cleaning-agent[ui]'", file=sys.stderr)
        return 2
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), "--server.port", str(args.port)]
    return stcli.main()


def cmd_web(args) -> int:
    try:
        import uvicorn

        from .web import create_app
    except ImportError:
        print("The website needs FastAPI: pip install 'csv-cleaning-agent[web]'", file=sys.stderr)
        return 2
    if args.host not in ("127.0.0.1", "localhost") and not __import__("os").environ.get("CSV_CLEAN_TOKEN"):
        print("Warning: anyone who can reach this address can upload files. Set CSV_CLEAN_TOKEN "
              "to require an access token.", file=sys.stderr)
    print(f"Open http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port} in a browser.")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="csv-clean", description="Clean messy CSV and Excel files.")
    ap.add_argument("--version", action="version", version=f"csv-clean {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, planner=True):
        p.add_argument("file", help="CSV, TSV, TXT or Excel file")
        p.add_argument("--sheet", help="Excel sheet (default: first)")
        p.add_argument("--show-values", action="store_true",
                       help="let the planner see values of personal-data columns (off by default)")
        p.add_argument("--hide", help="comma-separated columns whose values the planner must not see")
        if planner:
            p.add_argument("--llm", metavar="PROVIDER:MODEL",
                           help="use an LLM planner, e.g. openai:gpt-4.1-mini, "
                                "anthropic:claude-sonnet-4-5, ollama:qwen2.5:7b")
            p.add_argument("--region", help="country for phone numbers without a country code, e.g. IN, US")

    p = sub.add_parser("run", help="profile, plan, review, clean and check a file")
    common(p)
    p.add_argument("--yes", action="store_true", help="accept every step without asking")
    p.add_argument("--out-dir", help="where to write outputs (default: ./cleaned next to the file)")
    p.add_argument("--format", choices=["csv", "xlsx"], default="csv")
    p.add_argument("--max-attempts", type=int, default=3, help="planning attempts (LLM only)")
    p.add_argument("--strict", action="store_true", help="exit with code 1 if any check fails")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("apply", help="apply a saved recipe (no LLM, same result every time)")
    p.add_argument("recipe")
    p.add_argument("file")
    p.add_argument("--sheet")
    p.add_argument("--out-dir")
    p.add_argument("--format", choices=["csv", "xlsx"], default="csv")
    p.add_argument("--allow-missing-columns", action="store_true",
                   help="skip steps for columns the file lacks instead of stopping")
    p.add_argument("--strict", action="store_true", help="exit with code 1 if any check fails")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("plan", help="write a recipe without applying it")
    common(p)
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("profile", help="summarise a file's columns and problems")
    common(p, planner=False)
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("export-script", help="turn a recipe into a standalone pandas script")
    p.add_argument("recipe")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("web", help="start the website (FastAPI)")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = this computer only; 0.0.0.0 = your network (set CSV_CLEAN_TOKEN)")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("ui", help="open the Streamlit interface")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(func=cmd_ui)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

