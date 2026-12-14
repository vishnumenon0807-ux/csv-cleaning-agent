"""The LangGraph agent: profile -> plan -> review -> apply -> validate, with loops.

    START -> profile -> plan --(invalid recipe, attempts left)--> plan
                          |
                          v
                       review  (pauses with interrupt() when a step needs a person)
                          |
                          v
                       apply -> validate --(errors, planner can learn, attempts left)--> plan
                                   |
                                   v
                                 finish -> END

Graph state holds only JSON-friendly data (profile, recipe, checks), so it can be
checkpointed. DataFrames live in the agent's in-memory cache, keyed by thread id.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .engine import CleanResult, apply_recipe
from .io import DEFAULT_SAMPLE_ROWS, load_table
from .ops import MapValues
from .planners import Planner, PlanError, RulePlanner
from .profile import profile as build_profile
from .recipe import Recipe
from .report import save_outputs
from .validation import Check, errors, feedback, validate


class State(TypedDict, total=False):
    path: str
    sheet: str | None
    auto_approve: bool
    profile: dict
    recipe: dict
    attempts: int
    feedback: list[str]
    plan_ok: bool
    approved: list[str]          # signatures of steps a person already approved
    review_log: list[dict]
    checks: list[dict]
    notes: list[str]
    summary: dict
    done_reason: str


@dataclass
class RunStatus:
    thread_id: str
    status: str                                  # "needs_review" or "done"
    review_items: list[dict] = field(default_factory=list)
    state: dict = field(default_factory=dict)

    @property
    def recipe(self) -> Recipe | None:
        return Recipe.model_validate(self.state["recipe"]) if self.state.get("recipe") else None

    @property
    def checks(self) -> list[Check]:
        return [Check(**c) for c in self.state.get("checks", [])]


def _signature(op) -> str:
    return json.dumps(op.model_dump(by_alias=True, exclude={"reason"}), sort_keys=True, default=str)


def review_items(recipe: Recipe, profile: dict, approved: set[str]) -> list[dict]:
    items = []
    for i, op in enumerate(recipe.ops, start=1):
        note = op.review_note(profile)
        if not note or _signature(op) in approved:
            continue
        item = {"step": i, "op": op.op, "description": op.describe(), "note": note, "reason": op.reason}
        if isinstance(op, MapValues):
            risky = set(op.risky_pairs())
            item["pairs"] = [{"index": j, "from": p.from_, "to": p.to, "needs_review": j in risky}
                             for j, p in enumerate(op.pairs)]
        items.append(item)
    return items


def apply_decision(recipe: Recipe, items: list[dict], decision: Any) -> tuple[Recipe, list[dict]]:
    """decision: "accept" / "reject" for everything, or
    {"steps": {step: "accept" | "reject" | {"reject_pairs": [index, ...]}}}.
    Steps not mentioned are accepted."""
    if decision in ("accept", True, None):
        per_step: dict = {}
    elif decision in ("reject", False):
        per_step = {it["step"]: "reject" for it in items}
    else:
        per_step = {int(k): v for k, v in (decision.get("steps") or {}).items()}

    ops, log = [], []
    for i, op in enumerate(recipe.ops, start=1):
        d = per_step.get(i, "accept")
        in_review = any(it["step"] == i for it in items)
        if d == "reject":
            log.append({"step": i, "op": op.op, "decision": "rejected"})
            continue
        if isinstance(d, dict) and isinstance(op, MapValues):
            drop = set(d.get("reject_pairs", []))
            kept = [p for j, p in enumerate(op.pairs) if j not in drop]
            dropped = [f"{p.from_} -> {p.to}" for j, p in enumerate(op.pairs) if j in drop]
            op = op.model_copy(update={"pairs": kept})
            log.append({"step": i, "op": op.op,
                        "decision": "accepted except " + ", ".join(dropped) if dropped else "accepted"})
            if not kept:
                continue
        elif in_review:
            log.append({"step": i, "op": op.op, "decision": "accepted"})
        ops.append(op)
    return recipe.model_copy(update={"ops": ops}), log


class CleaningAgent:
    def __init__(self, planner: Planner | None = None, *, private: bool = True,
                 hide_columns: set[str] | None = None, max_attempts: int = 3,
                 failure_threshold: float = 0.02, sample_rows: int = DEFAULT_SAMPLE_ROWS,
                 checkpointer: Any = None):
        self.planner = planner or RulePlanner()
        self.private = private
        self.hide_columns = hide_columns or set()
        self.max_attempts = max_attempts
        self.failure_threshold = failure_threshold
        self.sample_rows = sample_rows
        self._full: dict[str, Any] = {}       # thread -> full DataFrame
        self._results: dict[str, CleanResult] = {}
        self._sources: dict[str, dict] = {}
        self._current_thread = ""
        self.graph = self._build().compile(checkpointer=checkpointer or InMemorySaver())

    # ---------------- nodes ----------------
    def _profile(self, state: State) -> dict:
        loaded = load_table(state["path"], sheet=state.get("sheet"), sample_rows=self.sample_rows)
        prof = build_profile(loaded, private=self.private, hide_columns=self.hide_columns)
        self._sources[self._current_thread] = loaded.info.to_dict()
        return {"profile": prof, "attempts": 0, "feedback": [], "approved": [], "review_log": [],
                "notes": []}

    def _plan(self, state: State) -> dict:
        attempts = state.get("attempts", 0) + 1
        previous = Recipe.model_validate(state["recipe"]) if state.get("recipe") else None
        notes = list(state.get("notes", []))
        try:
            recipe = self.planner.plan(state["profile"], state.get("feedback") or None, previous)
            problems = recipe.problems(list(state["profile"]["column_profiles"]))
            if problems:
                raise PlanError("; ".join(problems))
        except PlanError as e:
            if attempts < self.max_attempts:
                return {"attempts": attempts, "plan_ok": False,
                        "feedback": [f"Your reply could not be used: {e}"]}
            notes.append(f"{self.planner.name} planner failed {attempts} times ({e}); "
                         f"used the rule-based recipe instead")
            recipe = RulePlanner(getattr(getattr(self.planner, "baseline", None), "region", None)
                                 ).plan(state["profile"])
        return {"recipe": recipe.model_dump(by_alias=True), "attempts": attempts, "plan_ok": True,
                "notes": notes}

    def _review(self, state: State) -> dict:
        recipe = Recipe.model_validate(state["recipe"])
        approved = set(state.get("approved", []))
        items = review_items(recipe, state["profile"], approved)
        if not items:
            return {}
        if state.get("auto_approve"):
            decision = "accept"
        else:
            decision = interrupt({"items": items, "recipe_yaml": recipe.to_yaml()})
        recipe, log = apply_decision(recipe, items, decision)
        if state.get("auto_approve"):
            log = [{**entry, "decision": "accepted automatically"} for entry in log]
        approved |= {_signature(op) for op in recipe.ops}
        return {"recipe": recipe.model_dump(by_alias=True), "approved": sorted(approved),
                "review_log": state.get("review_log", []) + log}

    def _apply(self, state: State) -> dict:
        thread = self._current_thread
        if thread not in self._full:
            self._full[thread] = load_table(state["path"], sheet=state.get("sheet"),
                                            sample_rows=10 ** 12).df
        recipe = Recipe.model_validate(state["recipe"])
        result = apply_recipe(recipe, self._full[thread])
        self._results[thread] = result
        return {"summary": result.summary()}

    def _validate(self, state: State) -> dict:
        recipe = Recipe.model_validate(state["recipe"])
        result = self._results[self._current_thread]
        checks = validate(recipe, result, state["profile"], self.failure_threshold)
        fb = feedback(checks, result, recipe, state["profile"]) if errors(checks) else []
        return {"checks": [c.to_dict() for c in checks], "feedback": fb}

    # ---------------- routing ----------------
    def _after_plan(self, state: State) -> str:
        return "review" if state.get("plan_ok") else "plan"

    def _after_validate(self, state: State) -> str:
        if not state.get("feedback"):
            return "finish"
        if self.planner.name == "rules":
            return "finish"           # rules give the same answer every time; no point retrying
        if state.get("attempts", 0) >= self.max_attempts:
            return "finish"
        return "plan"

    def _finish(self, state: State) -> dict:
        if not state.get("feedback"):
            return {"done_reason": "all checks passed"}
        return {"done_reason": "finished with failed checks; see the report"}

    def _build(self) -> StateGraph:
        g = StateGraph(State)
        g.add_node("profile", self._profile)
        g.add_node("plan", self._plan)
        g.add_node("review", self._review)
        g.add_node("apply", self._apply)
        g.add_node("validate", self._validate)
        g.add_node("finish", self._finish)
        g.add_edge(START, "profile")
        g.add_edge("profile", "plan")
        g.add_conditional_edges("plan", self._after_plan, ["plan", "review"])
        g.add_edge("review", "apply")
        g.add_edge("apply", "validate")
        g.add_conditional_edges("validate", self._after_validate, ["plan", "finish"])
        g.add_edge("finish", END)
        return g

    # ---------------- public API ----------------
    def _status(self, thread_id: str, out: dict) -> RunStatus:
        interrupts = out.get("__interrupt__") or []
        state = {k: v for k, v in out.items() if k != "__interrupt__"}
        if interrupts:
            return RunStatus(thread_id, "needs_review", interrupts[0].value["items"], state)
        return RunStatus(thread_id, "done", [], state)

    def start(self, path: str | Path, sheet: str | None = None, auto_approve: bool = False,
              thread_id: str | None = None) -> RunStatus:
        thread_id = thread_id or uuid.uuid4().hex
        self._current_thread = thread_id
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
        out = self.graph.invoke({"path": str(path), "sheet": sheet, "auto_approve": auto_approve}, config)
        return self._status(thread_id, out)

    def resume(self, thread_id: str, decision: Any = "accept") -> RunStatus:
        self._current_thread = thread_id
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
        out = self.graph.invoke(Command(resume=decision), config)
        return self._status(thread_id, out)

    def result(self, thread_id: str) -> CleanResult:
        return self._results[thread_id]

    def save(self, status: RunStatus, out_dir: str | Path, fmt: str = "csv") -> dict[str, str]:
        st = status.state
        stem = Path(st["path"]).stem
        source = self._sources.get(status.thread_id, {})
        return save_outputs(out_dir, stem, status.recipe, self.result(status.thread_id),
                            status.checks, source, self.planner.name, st.get("review_log", []),
                            st.get("notes", []), fmt)


def clean(path: str | Path, out_dir: str | Path | None = None, planner: Planner | None = None,
          region: str | None = None, private: bool = True, **kwargs) -> tuple[CleanResult, RunStatus]:
    """One call, no review prompts: profile, plan, apply, validate, and optionally save."""
    agent = CleaningAgent(planner or RulePlanner(region=region), private=private, **kwargs)
    status = agent.start(path, auto_approve=True)
    if out_dir:
        agent.save(status, out_dir)
    return agent.result(status.thread_id), status
