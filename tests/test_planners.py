import pytest

from csv_cleaning_agent.io import load_table
from csv_cleaning_agent.ops import DropColumns, MapValues, ParseDates, ValuePair
from csv_cleaning_agent.planners import PlanError, RulePlanner, extract_json, shape_to_date_format
from csv_cleaning_agent.profile import profile


@pytest.mark.parametrize("shape,dayfirst,fmt", [
    ("99/99/9999", True, "%d/%m/%Y"),
    ("99/99/9999", False, "%m/%d/%Y"),
    ("99.99.99", True, "%d.%m.%y"),
    ("99-aaa-9999", True, "%d-%b-%Y"),
    ("aaaa 99, 9999", True, "%B %d, %Y"),
    ("9999/99/99", True, "%Y/%m/%d"),
    ("99/99/9999 99:99", True, "%d/%m/%Y %H:%M"),
    ("aaaa", True, None),
])
def test_shape_to_date_format(shape, dayfirst, fmt):
    assert shape_to_date_format(shape, dayfirst) == fmt


def plan_for(tmp_path, text, **kwargs):
    p = tmp_path / "t.csv"
    p.write_text(text, encoding="utf-8")
    prof = profile(load_table(p))
    return prof, RulePlanner(**kwargs).plan(prof)


def test_month_first_dates_detected_from_evidence(tmp_path):
    rows = "\n".join(f"{m:02d}/{d:02d}/2025" for m, d in [(1, 25), (3, 14), (2, 3), (4, 5)])
    _, recipe = plan_for(tmp_path, "when\n" + rows + "\n")
    op = next(o for o in recipe.ops if isinstance(o, ParseDates))
    assert op.dayfirst is False and "%m/%d/%Y" in op.formats


def test_ids_stay_text_and_get_a_uniqueness_check(tmp_path):
    rows = "\n".join(f"{i:05d},{i * 10}" for i in range(1, 80))
    _, recipe = plan_for(tmp_path, "Customer ID,Amount\n" + rows + "\n")
    assert not any(o.op == "parse_numbers" and o.column == "customer_id" for o in recipe.ops)
    assert any(e.expect == "unique" and e.columns == ["customer_id"] for e in recipe.expectations)
    amount = next(o for o in recipe.ops if o.op == "parse_numbers")
    assert amount.integer is True


def test_phone_columns_are_not_treated_as_ids(tmp_path):
    rows = "\n".join(f"98765{i:05d}" for i in range(80))
    _, recipe = plan_for(tmp_path, "Phone No\n" + rows + "\n", region="IN")
    assert not any(e.expect == "unique" for e in recipe.expectations)
    assert any(o.op == "normalise_phone" for o in recipe.ops)


def test_phone_left_alone_without_region(tmp_path):
    rows = "\n".join(f"98765{i:05d}" for i in range(20))
    _, recipe = plan_for(tmp_path, "mobile\n" + rows + "\n")
    assert not any(o.op == "normalise_phone" for o in recipe.ops)
    assert "--region" in recipe.description


def test_empty_columns_dropped_without_review(tmp_path):
    prof, recipe = plan_for(tmp_path, "a,b\n1,\n2,\n")
    drop = next(o for o in recipe.ops if isinstance(o, DropColumns))
    assert drop.columns == ["b"] and drop.review_note(prof) is None


def test_case_only_merges_need_no_review_but_typos_do():
    op = MapValues(column="c", pairs=[ValuePair(from_="pune", to="Pune"),
                                      ValuePair(from_="Chenai", to="Chennai")])
    assert op.risky_pairs() == [1]


def test_extract_json_from_fenced_or_bare_reply():
    assert extract_json('text ```json\n{"ops": []}\n``` more') == {"ops": []}
    assert extract_json('Here: {"ops": [1]} done') == {"ops": [1]}
    with pytest.raises(PlanError):
        extract_json("no json here")


def test_saved_recipe_fixes_new_case_variants_and_flags_unknown_values(tmp_path):
    from csv_cleaning_agent.engine import apply_recipe
    from csv_cleaning_agent.validation import validate
    import pandas as pd
    first = "city\n" + "\n".join(["Pune"] * 5 + ["pune"] * 2 + ["Kolkata"] * 4 + ["Delhi"] * 3) + "\n"
    _, recipe = plan_for(tmp_path, first)
    later = pd.DataFrame({"city": ["kolkata", " DELHI", "PUNE", "Gurgaon"]})
    result = apply_recipe(recipe, later)
    assert result.df["city"].tolist() == ["Kolkata", "Delhi", "Pune", "Gurgaon"]
    check = next(c for c in validate(recipe, result, {}) if "expected values" in c.name)
    assert not check.passed and "Gurgaon" in check.detail
