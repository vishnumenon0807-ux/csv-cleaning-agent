"""Web interface. Start with: csv-clean ui   (or: streamlit run csv_cleaning_agent/app.py)

Everything runs on the machine hosting the app. With the rule planner nothing
leaves it; with an LLM planner only the column profile is sent, never rows.
API keys come from the usual environment variables (OPENAI_API_KEY,
ANTHROPIC_API_KEY, GOOGLE_API_KEY); Ollama needs none.
"""
from __future__ import annotations

import io
import random
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from csv_cleaning_agent.agent import CleaningAgent
from csv_cleaning_agent.engine import SchemaError, apply_recipe
from csv_cleaning_agent.export import recipe_to_script
from csv_cleaning_agent.io import load_table
from csv_cleaning_agent.planners import LLMPlanner, RulePlanner
from csv_cleaning_agent.recipe import Recipe
from csv_cleaning_agent.report import markdown_report
from csv_cleaning_agent.validation import validate

st.set_page_config(page_title="CSV cleaning agent", layout="wide")
ss = st.session_state
WORKDIR = Path(tempfile.gettempdir()) / "csv-cleaning-agent-ui"
WORKDIR.mkdir(exist_ok=True)


def save_upload(name: str, data: bytes) -> Path:
    path = WORKDIR / f"{random.getrandbits(32):08x}_{Path(name).name}"
    path.write_bytes(data)
    return path


def sample_file() -> Path:
    from csv_cleaning_agent.sample_data import make_clean, make_messy
    rng = random.Random(7)
    out = WORKDIR / "sample"
    out.mkdir(exist_ok=True)
    make_messy(make_clean(300, rng), rng).to_csv(out / "orders_messy.csv", index=False)
    return out / "orders_messy.csv"


def downloads(prefix: str, recipe: Recipe, result, report_md: str) -> None:
    c1, c2, c3 = st.columns(3)
    c1.download_button("Cleaned CSV", result.df.to_csv(index=False).encode("utf-8"),
                       f"{prefix}.cleaned.csv", "text/csv", type="primary")
    xbuf = io.BytesIO()
    result.df.to_excel(xbuf, index=False)
    c1.download_button("Cleaned Excel", xbuf.getvalue(), f"{prefix}.cleaned.xlsx")
    c2.download_button("Recipe (YAML)", recipe.to_yaml().encode("utf-8"), f"{prefix}.recipe.yaml")
    c2.download_button("Standalone Python script", recipe_to_script(recipe).encode("utf-8"),
                       f"clean_{prefix}.py")
    c3.download_button("Report (Markdown)", report_md.encode("utf-8"), f"{prefix}.report.md")
    if len(result.issues):
        c3.download_button("Issues CSV", result.issues.to_csv(index=False).encode("utf-8"),
                           f"{prefix}.issues.csv")
    if len(result.rejected):
        c3.download_button("Rejected rows CSV", result.rejected.to_csv(index=False).encode("utf-8"),
                           f"{prefix}.rejected.csv")


def show_result(prefix: str, recipe: Recipe, result, checks, before: pd.DataFrame, report_md: str):
    s = result.summary()
    m = st.columns(4)
    m[0].metric("Rows in", s["rows_in"])
    m[1].metric("Rows out", s["rows_out"])
    m[2].metric("Values not converted", s["cells_with_issues"])
    failed = [c for c in checks if not c.passed and c.severity == "error"]
    m[3].metric("Checks passed", f"{len(checks) - len(failed)} / {len(checks)}")
    for w in result.warnings:
        st.warning(w)

    st.subheader("Download")
    downloads(prefix, recipe, result, report_md)

    tab_after, tab_before, tab_steps, tab_checks, tab_issues = st.tabs(
        ["Cleaned", "Original", "Steps", "Checks", "Issues and rejected rows"])
    tab_after.dataframe(result.df.head(200), width="stretch")
    tab_before.dataframe(before.head(200), width="stretch")
    tab_steps.dataframe(pd.DataFrame([{
        "step": x.step, "what": x.description, "why": x.reason, "changed": x.cells_changed,
        "failed": x.failures, "dropped": x.rows_dropped, "flagged": x.flagged,
        "error": x.error or x.skipped or ""} for x in result.steps]), width="stretch",
        hide_index=True)
    for c in checks:
        icon = "✅" if c.passed else ("❌" if c.severity == "error" else "⚠️")
        tab_checks.write(f"{icon} **{c.name}**: {c.detail}")
    if not checks:
        tab_checks.write("No checks in this recipe.")
    tab_issues.write("Values that could not be converted (now missing in the output):")
    tab_issues.dataframe(result.issues, width="stretch", hide_index=True)
    tab_issues.write("Rows removed:")
    tab_issues.dataframe(result.rejected, width="stretch", hide_index=True)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    planner_kind = st.radio("Planner", ["Rules (offline)", "LLM"], key="planner_kind",
                            help="Rules run locally and cost nothing. An LLM adds world knowledge "
                                 "(old city names, abbreviations, wrong units).")
    model = ""
    if planner_kind == "LLM":
        model = st.text_input("Model", "openai:gpt-4.1-mini", key="model",
                              help="provider:model, e.g. anthropic:claude-sonnet-4-5 or ollama:qwen2.5:7b")
    region = st.text_input("Phone region", "", key="region",
                           help="Country for numbers without a country code, e.g. IN, US, GB").strip() or None
    private = st.toggle("Private mode", True, key="private",
                        help="The planner never sees values from columns that look like personal data.")
    hide = st.text_input("Also hide these columns", "", key="hide", help="Comma-separated")
    auto = st.toggle("Accept all steps without review", False, key="auto")

st.title("CSV cleaning agent")
tab_clean, tab_apply = st.tabs(["Clean a file", "Apply a saved recipe"])

# ---------------- clean a file ----------------
with tab_clean:
    upload = st.file_uploader("CSV, TSV or Excel file", type=["csv", "tsv", "txt", "xlsx", "xls"],
                              key="upload")
    col_a, col_b = st.columns([1, 4])
    start = col_a.button("Clean it", type="primary", disabled=upload is None, key="start")
    use_sample = col_b.button("Try with sample data", key="sample")

    if start or use_sample:
        path = sample_file() if use_sample else save_upload(upload.name, upload.getvalue())
        try:
            planner = (LLMPlanner(model, region=region) if planner_kind == "LLM"
                       else RulePlanner(region=region if not use_sample else (region or "IN")))
        except Exception as e:  # missing extra or bad model string
            st.error(f"Could not set up the planner: {e}")
            st.stop()
        agent = CleaningAgent(planner, private=private,
                              hide_columns={c.strip() for c in hide.split(",") if c.strip()})
        with st.spinner("Profiling, planning and cleaning..."):
            try:
                ss.status = agent.start(path, auto_approve=auto)
            except Exception as e:
                st.error(f"Failed: {type(e).__name__}: {e}")
                st.stop()
        ss.agent, ss.path = agent, path

    status = ss.get("status")
    if status is not None and status.status == "needs_review":
        st.subheader("Review")
        st.write("These steps change data in ways a person should confirm. Untick anything wrong.")
        with st.form("review"):
            choices = {}
            for it in status.review_items:
                st.markdown(f"**Step {it['step']}: {it['description']}**  \n{it['note']}"
                            + (f"  \n_Why: {it['reason']}_" if it.get("reason") else ""))
                risky = [p for p in it.get("pairs", []) if p["needs_review"]]
                if risky:
                    table = pd.DataFrame([{"apply": True, "from": p["from"], "to": p["to"],
                                           "index": p["index"]} for p in risky])
                    choices[it["step"]] = st.data_editor(
                        table, key=f"pairs_{it['step']}", hide_index=True,
                        column_config={"index": None}, disabled=["from", "to"])
                else:
                    choices[it["step"]] = st.checkbox("Apply this step", True, key=f"step_{it['step']}")
            submitted = st.form_submit_button("Continue", type="primary")
        if submitted:
            steps = {}
            for step, choice in choices.items():
                if isinstance(choice, pd.DataFrame):
                    rejected = choice.loc[~choice["apply"], "index"].tolist()
                    steps[step] = "reject" if len(rejected) == len(choice) else {"reject_pairs": rejected}
                elif not choice:
                    steps[step] = "reject"
            with st.spinner("Cleaning..."):
                ss.status = ss.agent.resume(status.thread_id, {"steps": steps})
            st.rerun()

    if status is not None and status.status == "done":
        agent: CleaningAgent = ss.agent
        result = agent.result(status.thread_id)
        prefix = Path(ss.path).stem.split("_", 1)[-1]
        source = agent._sources.get(status.thread_id, {})
        report_md = markdown_report(source, status.recipe, result, status.checks, agent.planner.name,
                                    status.state.get("review_log", []), status.state.get("notes", []))
        for n in status.state.get("notes", []):
            st.info(n)
        before = load_table(ss.path, sample_rows=1000).df
        show_result(prefix, status.recipe, result, status.checks, before, report_md)
        with st.expander("Recipe"):
            st.code(status.recipe.to_yaml(), language="yaml")
            st.caption("Save it and use the 'Apply a saved recipe' tab (or `csv-clean apply`) on "
                       "next month's file. No LLM needed.")

# ---------------- apply a saved recipe ----------------
with tab_apply:
    rfile = st.file_uploader("Recipe (.yaml)", type=["yaml", "yml"], key="recipe_up")
    dfile = st.file_uploader("Data file", type=["csv", "tsv", "txt", "xlsx", "xls"], key="data_up")
    allow_missing = st.checkbox("Skip steps for columns the file doesn't have", key="allow_missing")
    if st.button("Apply", type="primary", disabled=not (rfile and dfile), key="apply"):
        try:
            recipe = Recipe.from_yaml(rfile.getvalue().decode("utf-8"))
            path = save_upload(dfile.name, dfile.getvalue())
            loaded = load_table(path, sheet=recipe.source.sheet, sample_rows=10 ** 12)
            result = apply_recipe(recipe, loaded.df, allow_missing_columns=allow_missing)
        except SchemaError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Could not apply the recipe: {type(e).__name__}: {e}")
            st.stop()
        checks = validate(recipe, result, {"column_profiles": {}})
        report_md = markdown_report(loaded.info.to_dict(), recipe, result, checks, "saved recipe", [], [])
        show_result(Path(dfile.name).stem, recipe, result, checks, loaded.df, report_md)
