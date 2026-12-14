import subprocess
import sys

import pandas as pd
import pytest

from csv_cleaning_agent import runtime as rt
from csv_cleaning_agent.engine import SchemaError, apply_recipe
from csv_cleaning_agent.export import recipe_to_script
from csv_cleaning_agent.recipe import Recipe

RECIPE = """
source_columns: [" Name ", "Amount", "When", "Phone", "City"]
ops:
  - op: rename_columns
    pairs: [{from: " Name ", to: name}, {from: Amount, to: amount}, {from: When, to: when},
            {from: Phone, to: phone}, {from: City, to: city}]
  - op: strip_whitespace
  - op: standardise_missing
  - op: change_case
    columns: [name]
    case: title
  - op: map_values
    column: city
    pairs: [{from: madras, to: Chennai}, {from: chennai, to: Chennai}]
  - op: parse_numbers
    column: amount
  - op: parse_dates
    column: when
    formats: ["%d/%m/%Y"]
  - op: normalise_phone
    column: phone
    default_region: IN
  - op: drop_duplicate_rows
expectations:
  - {expect: type, column: amount, type: number}
"""


def messy():
    return pd.DataFrame({
        " Name ": ["  asha  rao", "Ravi", "NA", "asha rao"],
        "Amount": ["₹1,200.50", "(45)", "abc", "₹1,200.50"],
        "When": ["2025-08-10", "05/02/2025", "nope", "2025-08-10"],
        "Phone": ["098765-43210", "+91 98765 43211", "12", "098765-43210"],
        "City": ["Madras", "chennai ", "Pune", "madras"],
    })


def test_recipe_round_trips_through_yaml():
    r = Recipe.from_yaml(RECIPE)
    assert Recipe.from_yaml(r.to_yaml()) == r


def test_apply_cleans_and_reports():
    res = apply_recipe(Recipe.from_yaml(RECIPE), messy())
    out = res.df
    assert list(out.columns) == ["name", "amount", "when", "phone", "city"]
    assert out["name"].tolist()[:2] == ["Asha Rao", "Ravi"]
    assert out["amount"].tolist()[:2] == [1200.5, -45.0]
    assert out["when"].tolist()[:2] == ["2025-08-10", "2025-02-05"]
    assert out["phone"].tolist()[:2] == ["+919876543210", "+919876543211"]
    assert out["city"].tolist() == ["Chennai", "Chennai", "Pune"]
    # Row 3's unparseable values are in the issues table with the original text.
    issues = res.issues.set_index("column")
    assert issues.loc["amount", "value"] == "abc" and issues.loc["amount", "row"] == 3
    assert issues.loc["when", "value"] == "nope"
    # Row 4 duplicated row 1 after cleaning and was rejected with a reason.
    assert res.rejected["row"].tolist() == [4]
    assert res.rejected["reason"].tolist() == ["duplicate row"]
    assert res.rows_in == 4 and res.rows_out == 3


def test_missing_columns_raise_unless_allowed():
    df = messy().drop(columns=["Phone"])
    with pytest.raises(SchemaError):
        apply_recipe(Recipe.from_yaml(RECIPE), df)
    res = apply_recipe(Recipe.from_yaml(RECIPE), df, allow_missing_columns=True)
    assert any("missing" in w for w in res.warnings)
    phone_step = [s for s in res.steps if s.op == "normalise_phone"][0]
    assert phone_step.skipped


def test_a_failing_step_does_not_stop_the_run():
    r = Recipe.from_yaml("""
ops:
  - {op: fill_missing, column: a, value: 0}
  - {op: scale_where, column: b, factor: 2, greater_than: 1}
""")
    df = pd.DataFrame({"a": [None, "1"], "b": [{"x": 1}, "5"]})  # dict breaks to_numeric
    res = apply_recipe(r, df)
    assert res.df["a"].tolist() == [0, "1"]


def test_static_check_catches_unknown_columns_and_bad_regex():
    r = Recipe.from_yaml("""
ops:
  - op: rename_columns
    pairs: [{from: A, to: a}]
  - {op: parse_numbers, column: A}
  - {op: regex_replace, column: a, pattern: "("}
""")
    problems = r.problems(["A"])
    assert any("'A'" in p for p in problems)
    assert any("invalid regex" in p for p in problems)


def test_dates_iso_first_so_dayfirst_does_not_swap_iso():
    out, failed = rt.parse_dates(pd.Series(["2025-08-10", "10/08/2025", "08.10.25"]),
                                 ["%d/%m/%Y", "%d.%m.%y"], dayfirst=True)
    assert out.tolist() == ["2025-08-10", "2025-08-10", "2025-10-08"]
    assert not failed.any()


def test_dates_keep_time_only_when_present():
    out, _ = rt.parse_dates(pd.Series(["2025-08-10 14:30", "2025-08-11"]))
    assert out.tolist() == ["2025-08-10 14:30", "2025-08-11 00:00"]
    out, _ = rt.parse_dates(pd.Series(["2025-08-10 00:00", "2025-08-11"]))
    assert out.tolist() == ["2025-08-10", "2025-08-11"]


def test_numbers_european_and_percent():
    out, failed = rt.parse_numbers(pd.Series(["1.234,50", "€ 7,25"]), decimal=",", thousands=".")
    assert out.tolist() == [1234.5, 7.25]
    out, _ = rt.parse_numbers(pd.Series(["12.5%", "100 %"]), percent=True)
    assert out.tolist() == [0.125, 1.0]


def test_integer_parse_flags_fractions():
    out, failed = rt.parse_numbers(pd.Series(["3", "4.5", None]), integer=True)
    assert out.tolist()[0] == 3 and failed.tolist() == [False, True, False]


def test_exported_script_gives_same_output(tmp_path):
    r = Recipe.from_yaml(RECIPE)
    src = tmp_path / "in.csv"
    messy().to_csv(src, index=False)
    raw = pd.read_csv(src, dtype=str, keep_default_na=False)
    expected = apply_recipe(r, raw).df

    script = tmp_path / "clean.py"
    script.write_text(recipe_to_script(r), encoding="utf-8")
    out_path = tmp_path / "out.csv"
    subprocess.run([sys.executable, str(script), str(src), str(out_path)], check=True,
                   capture_output=True)
    got = pd.read_csv(out_path, dtype=str, keep_default_na=False)
    want = pd.read_csv(pd.io.common.StringIO(expected.to_csv(index=False)), dtype=str,
                       keep_default_na=False)
    pd.testing.assert_frame_equal(got, want)
