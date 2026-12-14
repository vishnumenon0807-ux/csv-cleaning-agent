"""Planners turn a profile into a recipe.

RulePlanner: deterministic heuristics. No LLM, no network, free. It handles the
mechanical fixes: headers, whitespace, placeholders, numbers, dates, phones,
case and typo variants, duplicates.

LLMPlanner: starts from the rule-based recipe and asks a chat model to improve
it with world knowledge (Madras -> Chennai, RTO -> returned, amounts entered in
paise), add checks, and fix problems reported by validation. Works with any
LangChain chat model: OpenAI, Anthropic, Google, Ollama and others.
"""
from __future__ import annotations

import json
import re
from typing import Any, Protocol

from pydantic import ValidationError

from . import runtime as rt
from .ops import (ChangeCase, DropColumns, DropDuplicateRows, DropEmptyRows, FlagOutliers,
                  MapValues, NormalisePhone, ParseDates, ParseNumbers, RenameColumns,
                  StandardiseMissing, StripWhitespace, ValuePair, catalogue)
from .recipe import (EXPECTATION_CLASSES, ExpectAllowedValues, ExpectPattern, ExpectType,
                     ExpectUnique, Recipe, SourceFormat)


class PlanError(Exception):
    """The planner's output could not be turned into a valid recipe."""


class Planner(Protocol):
    name: str

    def plan(self, profile: dict, feedback: list[str] | None = None,
             previous: Recipe | None = None) -> Recipe: ...


ID_HEADER = re.compile(r"(^|_)(id|code|no|num|number|ref|key|sku)$")
EMAIL_PATTERN = r"[^@\s]+@[^@\s]+\.[^@\s]+"
E164_PATTERN = r"\+\d{8,15}"


def shape_to_date_format(shape: str, dayfirst: bool) -> str | None:
    """'99/99/9999' -> '%d/%m/%Y'; '99-aaa-9999' -> '%d-%b-%Y'; 'aaaa 99, 9999' -> '%B %d, %Y'."""
    date_part, _, time_part = shape.partition(" 99:")
    tokens = re.findall(r"9+|a+|[^9a]+", date_part)
    fields = [t for t in tokens if t[0] in "9a"]
    if len(fields) != 3:
        return None
    numeric = [t for t in fields if t[0] == "9"]
    out = []
    if any(t[0] == "a" for t in fields):                     # month written as a word
        for t in tokens:
            if t[0] == "a":
                out.append("%b" if len(t) == 3 else "%B")
            elif t[0] == "9":
                out.append("%Y" if len(t) == 4 else "%d")
            else:
                out.append(t)
    else:
        if len(numeric[0]) == 4:
            order = ["%Y", "%m", "%d"]
        else:
            last = "%Y" if len(numeric[2]) == 4 else "%y"
            order = ["%d", "%m", last] if dayfirst else ["%m", "%d", last]
        it = iter(order)
        out = [next(it) if t[0] == "9" else t for t in tokens]
    fmt = "".join(out)
    if time_part:
        fmt += " %H:%M" + (":%S" if time_part.count(":") >= 1 else "")
    return fmt


class RulePlanner:
    name = "rules"

    def __init__(self, region: str | None = None):
        self.region = region

    def plan(self, profile: dict, feedback: list[str] | None = None,
             previous: Recipe | None = None) -> Recipe:
        cols: dict[str, dict] = profile["column_profiles"]
        notes: list[str] = []
        ops: list = []
        expectations: list = []

        # ---- headers ----
        empty = [c for c, p in cols.items() if p.get("entirely_empty")]
        new_name, used = {}, set()
        for c in cols:
            if c in empty:
                continue
            base = (f"column_{c.split(': ', 1)[1]}" if c.startswith("Unnamed: ") else rt.snake_case(c))
            name, k = base, 2
            while name in used:
                name, k = f"{base}_{k}", k + 1
            used.add(name)
            new_name[c] = name
        if empty:
            ops.append(DropColumns(columns=empty, reason="These columns have no values at all."))
        pairs = [ValuePair(from_=c, to=n) for c, n in new_name.items() if c != n]
        if pairs:
            ops.append(RenameColumns(pairs=pairs, reason="Consistent snake_case headers without stray spaces."))

        # ---- whitespace and placeholders ----
        if any(p.get("padded_whitespace") or p.get("double_spaces") for p in cols.values()):
            ops.append(StripWhitespace(reason="Some values have extra spaces."))
        found = {t.strip().lower() for p in cols.values() for t in p.get("missing_tokens", [])}
        tokens = list(dict.fromkeys(rt.DEFAULT_MISSING_TOKENS + sorted(found)))
        ops.append(StandardiseMissing(tokens=tokens,
                                      reason="Placeholders like 'NA' and '-' become real missing values."))

        # ---- per column ----
        for c, p in cols.items():
            if c not in new_name:
                continue
            n = new_name[c]
            kind = p.get("looks_like")
            numeric = p.get("numeric_after_cleanup_ratio", 0)
            # IDs stay text (leading zeros matter). Personal-data columns are never IDs here.
            # Without an ID-like header, call it an ID only if the values are unique digit
            # strings of one fixed width (10001, 00042). Unique amounts vary in width.
            shapes = list(p.get("formats", {}))
            fixed_width_digits = len(shapes) == 1 and set(shapes[0]) == {"9"}
            id_like = kind is None and (
                bool(ID_HEADER.search(n))
                or (p.get("unique_ratio", 0) >= 0.95 and fixed_width_digits
                    and p.get("distinct", 0) > 50))

            if kind == "email":
                ops.append(ChangeCase(columns=[n], case="lower", reason="Email addresses are case-insensitive."))
                expectations.append(ExpectPattern(column=n, pattern=EMAIL_PATTERN))
            elif kind == "phone":
                if self.region:
                    ops.append(NormalisePhone(column=n, default_region=self.region,
                                              reason=f"One phone format (E.164); numbers without a "
                                                     f"country code are read as {self.region}."))
                    expectations.append(ExpectPattern(column=n, pattern=E164_PATTERN))
                else:
                    notes.append(f"{n}: pass a region (e.g. --region IN) to format phone numbers.")
            elif kind == "person_name":
                if p.get("has_case_variants"):
                    ops.append(ChangeCase(columns=[n], case="title", reason="Names were in mixed case."))
            elif p.get("date_ratio", 0) >= 0.8:
                day_ev, month_ev = p.get("day_first_evidence", 0), p.get("month_first_evidence", 0)
                dayfirst = day_ev >= month_ev
                formats = []
                for shape in p.get("formats", {}):
                    fmt = shape_to_date_format(shape, dayfirst)
                    if fmt and fmt not in formats and not fmt.startswith("%Y-%m-%d"):
                        formats.append(fmt)
                why = "Dates were written in several formats."
                if p.get("ambiguous_day_month"):
                    why += (f" Day comes first: {day_ev} dates only make sense that way, "
                            f"{month_ev} the other way." if dayfirst else
                            f" Month comes first: {month_ev} dates only make sense that way, "
                            f"{day_ev} the other way.")
                ops.append(ParseDates(column=n, formats=formats, dayfirst=dayfirst, reason=why))
                expectations.append(ExpectType(column=n, type="date"))
            elif numeric >= 0.9 and not id_like:
                summary = p.get("numeric_summary", {})
                integer = bool(summary.get("all_whole_numbers"))
                ops.append(ParseNumbers(column=n, integer=integer,
                                        reason="Numbers stored as text, some with currency symbols "
                                               "or thousands separators." if p.get("numeric_ratio", 1) < 1
                                        else "Numbers stored as text."))
                expectations.append(ExpectType(column=n, type="integer" if integer else "number"))
                if summary.get("outliers"):
                    ops.append(FlagOutliers(column=n, reason=f"{summary['outliers']} values are far "
                                                             f"outside the usual range."))
            elif p.get("values") and not p.get("values_hidden") and (
                    p.get("similar_values") or (p.get("distinct", 0) <= 25 and p.get("unique_ratio", 1) < 0.5)):
                # A category column. Merge look-alike spellings into the most common one, and
                # list every canonical value too: matching ignores case and spacing, so a
                # saved recipe also fixes "kolkata" or "PUNE " in next month's file.
                counts = p.get("values", {})
                map_pairs, canonical_values = [], []
                grouped = set()
                for group in p.get("similar_values", []):
                    canonical = max(group, key=lambda v: counts.get(v, 0))
                    canonical_values.append(canonical)
                    grouped.update(group)
                    map_pairs += [ValuePair(from_=v, to=canonical) for v in group if v != canonical]
                canonical_values += [v for v in counts if v not in grouped]
                map_pairs += [ValuePair(from_=v, to=v) for v in canonical_values]
                ops.append(MapValues(column=n, pairs=map_pairs,
                                     reason="The same value was spelled several ways; the most common "
                                            "spelling is kept." if p.get("similar_values") else
                                            "Fixes case and spacing variants of these values in "
                                            "future files."))
                if len(canonical_values) <= 25:
                    expectations.append(ExpectAllowedValues(column=n, values=sorted(canonical_values)))

            if id_like and p.get("unique_ratio", 0) >= 0.95:
                expectations.append(ExpectUnique(columns=[n]))

        # ---- rows ----
        ops.append(DropEmptyRows(reason="Rows with no values at all."))
        if profile.get("exact_duplicate_rows") or any(
                v for k, v in profile.items() if k.startswith("duplicates_after_normalising")):
            ops.append(DropDuplicateRows(reason="Some rows repeat exactly once cleaned."))

        src = profile.get("source", {})
        description = "Rule-based recipe."
        if notes:
            description += " Notes: " + " ".join(notes)
        return Recipe(
            description=description,
            source_columns=list(cols),
            source=SourceFormat(encoding=src.get("encoding"), delimiter=src.get("delimiter"),
                                header_row=src.get("header_row", 0), sheet=src.get("sheet")),
            ops=ops,
            expectations=expectations,
        )


# ---------------- LLM planner ----------------

SYSTEM_PROMPT = """You clean messy tables by writing a cleaning recipe. You never see the raw \
rows, only a profile of each column (counts, formats, and for non-personal columns the values).

Reply with ONLY one JSON object, no prose:
{{"description": "<one line>", "ops": [...], "expectations": [...]}}

Operations, applied in order. Each is an object with "op" plus its arguments, and a short \
"reason". After rename_columns, later steps must use the new names.
{ops}

Expectations, checked on the cleaned table (use final column names). Each has "expect" plus \
its arguments.
{expectations}

How to work:
- You get a baseline recipe made by simple rules. Keep its steps unless one is wrong, and add \
what rules cannot know.
- Rules only merge spellings that look alike. Use your knowledge to map every variant of a \
category to one canonical value: old and new place names (Madras -> Chennai, Bombay -> Mumbai, \
Calcutta -> Kolkata), abbreviations and codes (BLR -> Bengaluru, Dlvd -> delivered, \
RTO -> returned), synonyms. Put all variants of one column in one map_values step, extending the \
baseline's pairs. Prefer the most common spelling unless there is a standard name.
- Only merge values that mean the same thing. When a merge is a judgement call (New Delhi vs \
Delhi), include it and say so in the reason; a person reviews merges before they run.
- Add allowed_values expectations for categorical columns once merged.
- Look at numeric_summary for values in the wrong unit (e.g. amounts 100x too big because they \
were entered in paise or cents) and use scale_where only when the gap is clear; say why.
- Columns with "values_hidden": true hold personal data. Do not guess their values; formatting \
steps only.
- Never drop rows or columns that contain data unless the profile clearly calls for it.
- Use exact column names from the profile. Do not invent columns.
- Do not add expectations the data will obviously fail."""

USER_TEMPLATE = """Profile of the file:
```json
{profile}
```

Baseline recipe from rules:
```json
{baseline}
```"""

FEEDBACK_TEMPLATE = """

Your previous recipe:
```json
{previous}
```

Problems found when it was checked or applied. Fix them and return the full corrected recipe:
{problems}"""


def expectation_catalogue() -> str:
    lines = []
    for cls in EXPECTATION_CLASSES:
        name = cls.model_fields["expect"].default
        args = [f"{f}: {str(fi.annotation).replace('typing.', '').replace(chr(60) + 'class ', '').replace('>', '')}"
                for f, fi in cls.model_fields.items() if f != "expect"]
        lines.append(f"- {name}({', '.join(args)}): {cls.__doc__.strip()}")
    return "\n".join(lines).replace("'", "")


def extract_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1]
    if not candidate:
        raise PlanError("the reply contained no JSON object")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        raise PlanError(f"the reply was not valid JSON: {e}") from e


def _message_text(msg: Any) -> str:
    text = getattr(msg, "text", None)
    if isinstance(text, str) and text:      # langchain-core 1.x: property (a str subclass)
        return str(text)
    if callable(text):                      # older versions: method
        text = text()
        if isinstance(text, str) and text:
            return text
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def profile_for_llm(profile: dict) -> dict:
    """Drop file-system details the model does not need."""
    out = dict(profile)
    src = dict(out.get("source", {}))
    for k in ("path", "bad_line_examples", "sheets"):
        src.pop(k, None)
    out["source"] = src
    return out


class LLMPlanner:
    name = "llm"

    def __init__(self, model: Any, region: str | None = None, temperature: float = 0):
        """model: a LangChain chat model, or a string like 'openai:gpt-4.1-mini',
        'anthropic:claude-sonnet-4-5' or 'ollama:qwen2.5:7b'."""
        if isinstance(model, str):
            try:
                from langchain.chat_models import init_chat_model
            except ImportError as e:
                raise ImportError("LLM planning needs extras: pip install 'csv-cleaning-agent[openai]' "
                                  "(or [anthropic], [ollama], [google])") from e
            provider, _, name = model.partition(":")
            model = init_chat_model(name, model_provider=provider, temperature=temperature)
        self.model = model
        self.baseline = RulePlanner(region=region)
        self.last_raw: str = ""

    def plan(self, profile: dict, feedback: list[str] | None = None,
             previous: Recipe | None = None) -> Recipe:
        from langchain_core.messages import HumanMessage, SystemMessage

        baseline = self.baseline.plan(profile)
        system = SYSTEM_PROMPT.format(ops=catalogue(), expectations=expectation_catalogue())
        user = USER_TEMPLATE.format(
            profile=json.dumps(profile_for_llm(profile), ensure_ascii=False),
            baseline=json.dumps({"ops": baseline.to_dict()["ops"],
                                 "expectations": baseline.to_dict()["expectations"]},
                                ensure_ascii=False))
        if feedback:
            prev = previous.to_dict() if previous else {}
            user += FEEDBACK_TEMPLATE.format(
                previous=json.dumps({k: prev.get(k) for k in ("ops", "expectations")}, ensure_ascii=False),
                problems="\n".join(f"- {f}" for f in feedback))

        reply = self.model.invoke([SystemMessage(system), HumanMessage(user)])
        self.last_raw = _message_text(reply)
        data = extract_json(self.last_raw)
        if not isinstance(data, dict) or "ops" not in data:
            raise PlanError('the JSON must be an object with an "ops" list')
        try:
            return Recipe.model_validate({
                "description": data.get("description") or "LLM recipe.",
                "source_columns": baseline.source_columns,
                "source": baseline.source.model_dump(),
                "ops": data["ops"],
                "expectations": data.get("expectations", []),
            })
        except ValidationError as e:
            errors = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                               for err in e.errors()[:10])
            raise PlanError(f"the recipe did not match the schema: {errors}") from e
