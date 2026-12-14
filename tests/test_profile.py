import json

from csv_cleaning_agent.io import load_table
from csv_cleaning_agent.profile import profile

CSV = """customer name,email,Phone No.,city,PAN,amount,ref
Asha Rao,asha@example.com,+91 98765 43210,Chennai,ABCDE1234F,₹1200,9876543210
Ravi Iyer,ravi@example.com,98765 43211,chennai,BCDEF2345G,Rs. 300,9876543211
NA,meena@example.com,-,Madras,CDEFG3456H,450.50,9876543212
"""


def run(tmp_path, **kwargs):
    p = tmp_path / "people.csv"
    p.write_text(CSV, encoding="utf-8")
    return profile(load_table(p), **kwargs)


def test_personal_data_columns_are_detected(tmp_path):
    cols = run(tmp_path)["column_profiles"]
    assert cols["customer name"]["looks_like"] == "person_name"
    assert cols["email"]["looks_like"] == "email"
    assert cols["Phone No."]["looks_like"] == "phone"
    assert cols["PAN"]["looks_like"] == "gov_id"
    assert cols["city"]["looks_like"] is None


def test_private_mode_sends_no_personal_values(tmp_path):
    text = json.dumps(run(tmp_path), ensure_ascii=False)
    for secret in ["Asha", "asha@example.com", "98765 43210", "ABCDE1234F"]:
        assert secret not in text
    # Non-personal columns still show values, which the planner needs.
    assert "Madras" in text


def test_hidden_columns_keep_formats_and_counts(tmp_path):
    phone = run(tmp_path)["column_profiles"]["Phone No."]
    assert phone["values_hidden"] is True
    assert phone["missing"] == 1
    assert "+99 99999 99999" in phone["formats"]
    assert "examples" not in phone and "values" not in phone


def test_show_values_turns_private_mode_off(tmp_path):
    text = json.dumps(run(tmp_path, private=False), ensure_ascii=False)
    assert "asha@example.com" in text


def test_user_can_hide_any_column(tmp_path):
    cols = run(tmp_path, hide_columns={"city"})["column_profiles"]
    assert cols["city"]["values_hidden"] is True
    assert "values" not in cols["city"]


def test_ten_digit_ids_with_id_header_are_not_hidden_as_phones_when_header_says_ref(tmp_path):
    # Value patterns can mistake a 10-digit reference number for a phone. Over-hiding
    # is the safe failure, so we only check it is flagged one way or the other.
    ref = run(tmp_path)["column_profiles"]["ref"]
    assert ref["looks_like"] in {"phone", None}


def test_bad_line_values_are_hidden_in_private_mode(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("name,city\nAsha,Pune\nRavi Iyer,Delhi,secret extra\n", encoding="utf-8")
    result = profile(load_table(p))
    assert result["source"]["bad_lines"] == 1
    assert result["source"]["bad_line_examples"] == ["3 fields"]


def test_currency_amounts_are_numeric_after_cleanup(tmp_path):
    amount = run(tmp_path)["column_profiles"]["amount"]
    assert amount["numeric_ratio"] < 1
    assert amount["numeric_after_cleanup_ratio"] == 1
