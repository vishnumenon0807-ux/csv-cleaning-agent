import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from csv_cleaning_agent import cli
from csv_cleaning_agent.agent import CleaningAgent, clean
from csv_cleaning_agent.io import load_table
from csv_cleaning_agent.planners import LLMPlanner, RulePlanner
from csv_cleaning_agent.profile import profile

from csv_cleaning_agent import sample_data as make_messy  # noqa: E402


@pytest.fixture
def messy_csv(tmp_path):
    rng = random.Random(3)
    clean_df = make_messy.make_clean(200, rng)
    path = tmp_path / "orders.csv"
    make_messy.make_messy(clean_df, rng).to_csv(path, index=False)
    return path


class ScriptedModel:
    """Stands in for a chat model: returns canned replies and records the prompts."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append("\n".join(m.content for m in messages))
        return AIMessage(content=self.replies.pop(0))


def good_llm_recipe(path) -> str:
    """What a sensible model would return: the baseline plus world-knowledge merges."""
    prof = profile(load_table(path))
    base = RulePlanner(region="IN").plan(prof).to_dict()
    for op in base["ops"]:
        if op["op"] == "map_values" and op["column"] == "city":
            op["pairs"] += [{"from": f, "to": t} for f, t in [
                ("Madras", "Chennai"), ("Bombay", "Mumbai"), ("Calcutta", "Kolkata"),
                ("Calcuta", "Kolkata"), ("BLR", "Bengaluru"), ("Bangalore", "Bengaluru"),
                ("Bengaluru Urban", "Bengaluru"), ("Poona", "Pune"), ("Kovai", "Coimbatore"),
                ("CBE", "Coimbatore"), ("Hyd", "Hyderabad"), ("NCT of Delhi", "Delhi"),
                ("New Delhi", "Delhi")]]
            op["pairs"] = [p for p in op["pairs"] if not (p["from"] == "Calcutta" and p["to"] == "Calcuta")]
        if op["op"] == "map_values" and op["column"] == "status":
            op["pairs"] += [{"from": "Dlvd", "to": "delivered"}, {"from": "RTO", "to": "returned"},
                            {"from": "In progress", "to": "pending"}]
    base["expectations"].append({"expect": "allowed_values", "column": "status",
                                 "values": ["delivered", "cancelled", "returned", "pending"]})
    return "Here you go:\n```json\n" + json.dumps({"description": "test", "ops": base["ops"],
                                                  "expectations": base["expectations"]}) + "\n```"


# ---------------- rules planner and graph ----------------

def test_rules_clean_passes_its_checks(messy_csv, tmp_path):
    result, status = clean(messy_csv, out_dir=tmp_path / "out", region="IN")
    assert status.state["done_reason"] == "all checks passed"
    assert result.rows_out == 200          # duplicates removed
    assert (tmp_path / "out" / "orders.cleaned.csv").exists()
    assert (tmp_path / "out" / "orders.recipe.yaml").exists()


def test_review_pauses_and_rejected_merges_are_left_out(messy_csv):
    agent = CleaningAgent(RulePlanner(region="IN"))
    status = agent.start(messy_csv)
    assert status.status == "needs_review"
    city = next(it for it in status.review_items if "city" in it["description"])
    typo = next(p for p in city["pairs"] if p["needs_review"])
    status = agent.resume(status.thread_id, {"steps": {city["step"]: {"reject_pairs": [typo["index"]]}}})
    assert status.status == "done"
    city_op = next(o for o in status.recipe.ops if o.op == "map_values" and o.column == "city")
    assert (typo["from"], typo["to"]) not in [(p.from_, p.to) for p in city_op.pairs]
    assert any("accepted except" in r["decision"] for r in status.state["review_log"])


def test_rejecting_a_whole_step(messy_csv):
    agent = CleaningAgent(RulePlanner(region="IN"))
    status = agent.start(messy_csv)
    step = status.review_items[0]["step"]
    status = agent.resume(status.thread_id, {"steps": {step: "reject"}})
    assert any(r["decision"] == "rejected" for r in status.state["review_log"])


# ---------------- LLM planner ----------------

def test_llm_planner_retries_after_bad_replies_then_succeeds(messy_csv):
    model = ScriptedModel([
        "Sure! I would clean the dates first.",                                  # no JSON
        json.dumps({"ops": [{"op": "parse_numbers", "column": "no_such_column"}]}),  # bad column
        good_llm_recipe(messy_csv),
    ])
    agent = CleaningAgent(LLMPlanner(model, region="IN"))
    status = agent.start(messy_csv, auto_approve=True)
    assert status.status == "done"
    assert status.state["attempts"] == 3
    assert "no JSON" in model.prompts[1] and "no_such_column" in model.prompts[2]
    out = agent.result(status.thread_id).df
    assert set(out["city"].dropna()) <= {"Chennai", "Mumbai", "Kolkata", "Bengaluru", "Pune",
                                         "Coimbatore", "Hyderabad", "Delhi"}
    assert set(out["status"].dropna()) == {"delivered", "cancelled", "returned", "pending"}


def test_llm_prompt_never_contains_personal_values(messy_csv):
    raw = pd.read_csv(messy_csv, dtype=str, keep_default_na=False)
    model = ScriptedModel([good_llm_recipe(messy_csv)])
    CleaningAgent(LLMPlanner(model, region="IN")).start(messy_csv, auto_approve=True)
    prompt = model.prompts[0]
    phones = [p for p in raw["Phone No."] if len(p) > 6]
    names = [n.strip() for n in raw["customer name"] if len(n.strip()) > 4]
    assert not any(p in prompt for p in phones)
    assert not any(n in prompt for n in names)
    assert "Madras" in prompt or "Chenai" in prompt      # category values are visible


def test_validation_failures_go_back_to_the_llm(messy_csv):
    bad = json.loads(good_llm_recipe(messy_csv).split("```json\n")[1].split("\n```")[0])
    bad["ops"].insert(3, {"op": "parse_numbers", "column": "city", "reason": "wrong on purpose"})
    model = ScriptedModel([json.dumps(bad), good_llm_recipe(messy_csv)])
    agent = CleaningAgent(LLMPlanner(model, region="IN"))
    status = agent.start(messy_csv, auto_approve=True)
    assert len(model.prompts) == 2
    assert "could not be converted" in model.prompts[1]
    assert status.state["done_reason"] == "all checks passed"


def test_llm_falls_back_to_rules_after_max_attempts(messy_csv):
    model = ScriptedModel(["nope", "still nope"])
    agent = CleaningAgent(LLMPlanner(model, region="IN"), max_attempts=2)
    status = agent.start(messy_csv, auto_approve=True)
    assert status.status == "done"
    assert any("rule-based recipe instead" in n for n in status.state["notes"])


def test_works_with_a_real_langchain_chat_model_class(messy_csv):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    model = GenericFakeChatModel(messages=iter([AIMessage(content=good_llm_recipe(messy_csv))]))
    status = CleaningAgent(LLMPlanner(model, region="IN")).start(messy_csv, auto_approve=True)
    assert status.state["done_reason"] == "all checks passed"


# ---------------- CLI ----------------

def test_cli_run_then_apply(messy_csv, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["run", str(messy_csv), "--region", "IN", "--yes", "--out-dir", str(out)]) == 0
    recipe = out / "orders.recipe.yaml"
    assert cli.main(["apply", str(recipe), str(messy_csv), "--out-dir", str(tmp_path / "again"),
                     "--strict"]) == 0
    a = (out / "orders.cleaned.csv").read_text(encoding="utf-8")
    b = (tmp_path / "again" / "orders.cleaned.csv").read_text(encoding="utf-8")
    assert a == b


def test_cli_apply_stops_when_columns_are_missing(messy_csv, tmp_path, capsys):
    out = tmp_path / "out"
    cli.main(["run", str(messy_csv), "--yes", "--out-dir", str(out)])
    df = pd.read_csv(messy_csv, dtype=str, keep_default_na=False).drop(columns=["status"])
    other = tmp_path / "next_month.csv"
    df.to_csv(other, index=False)
    assert cli.main(["apply", str(out / "orders.recipe.yaml"), str(other)]) == 2
    assert "missing columns" in capsys.readouterr().err


def test_cli_review_without_a_terminal_exits_cleanly(messy_csv, monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["run", str(messy_csv), "--region", "IN"]) == 2
    assert "--yes" in capsys.readouterr().err


def test_cli_interactive_review(messy_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    answers = iter(["1", "r", "", "", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert cli.main(["run", str(messy_csv), "--region", "IN", "--out-dir", str(tmp_path / "o")]) == 0
    report = (tmp_path / "o" / "orders.report.md").read_text(encoding="utf-8")
    assert "accepted except" in report and "rejected" in report


def test_cli_export_script(messy_csv, tmp_path):
    out = tmp_path / "out"
    cli.main(["run", str(messy_csv), "--yes", "--out-dir", str(out)])
    script = tmp_path / "clean.py"
    assert cli.main(["export-script", str(out / "orders.recipe.yaml"), "-o", str(script)]) == 0
    assert "def clean(path)" in script.read_text(encoding="utf-8")


# ---------------- web UI ----------------

def test_web_ui_sample_flow():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = Path(__file__).resolve().parent.parent / "csv_cleaning_agent" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120).run()
    assert not at.exception
    at.button(key="sample").click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows out"] == "300"
