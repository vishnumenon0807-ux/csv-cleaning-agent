import pandas as pd
import pytest

from csv_cleaning_agent.io import detect_encoding, load_table


def write(tmp_path, name, text, encoding="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(encoding))
    return p


def test_plain_utf8_comma(tmp_path):
    p = write(tmp_path, "a.csv", "id,city\n1,Chennai\n2,Pune\n")
    out = load_table(p)
    assert out.info.encoding == "utf-8"
    assert out.info.delimiter == ","
    assert list(out.df.columns) == ["id", "city"]
    assert out.df["city"].tolist() == ["Chennai", "Pune"]


def test_cells_stay_as_text(tmp_path):
    p = write(tmp_path, "a.csv", "id,amount,note\n007,NA, padded \n")
    row = load_table(p).df.iloc[0]
    assert row["id"] == "007"          # leading zeros kept
    assert row["amount"] == "NA"       # not turned into NaN
    assert row["note"] == " padded "   # whitespace kept for the profiler to see


def test_excel_style_cp1252_semicolon(tmp_path):
    # What Excel on a European-locale Windows machine writes by default.
    p = write(tmp_path, "b.csv", "name;price\nCafé;€4,50\nCrème;€3,00\n", encoding="cp1252")
    out = load_table(p)
    assert out.info.encoding == "cp1252"
    assert out.info.delimiter == ";"
    assert out.df["name"].tolist() == ["Café", "Crème"]
    assert out.df["price"].tolist() == ["€4,50", "€3,00"]


def test_utf8_bom_is_not_part_of_first_header(tmp_path):
    p = tmp_path / "c.csv"
    p.write_bytes(b"\xef\xbb\xbfid,name\n1,A\n")
    out = load_table(p)
    assert out.info.encoding == "utf-8-sig"
    assert list(out.df.columns) == ["id", "name"]


def test_utf16_tab_separated(tmp_path):
    # Excel's "Unicode Text" export.
    p = write(tmp_path, "d.txt", "id\tcity\n1\tகோவை\n", encoding="utf-16")
    out = load_table(p)
    assert out.info.encoding == "utf-16"
    assert out.info.delimiter == "\t"
    assert out.df["city"].tolist() == ["கோவை"]


def test_title_rows_above_header_are_skipped(tmp_path):
    text = "Sales report\nGenerated 01/12/2026\n\nid,city,amount\n1,Pune,10\n2,Delhi,20\n"
    out = load_table(write(tmp_path, "e.csv", text))
    assert list(out.df.columns) == ["id", "city", "amount"]
    assert out.info.header_row == 3
    assert out.info.preamble == ["Sales report", "Generated 01/12/2026"]
    assert len(out.df) == 2


def test_rows_with_too_many_fields_are_counted(tmp_path):
    text = "id,city\n1,Pune\n2,Delhi,extra,fields\n3,Chennai\n"
    out = load_table(write(tmp_path, "f.csv", text))
    assert out.info.bad_lines == 1
    assert out.info.bad_line_examples == [["2", "Delhi", "extra", "fields"]]
    assert out.df["id"].tolist() == ["1", "3"]


def test_quoted_delimiters_do_not_confuse_detection(tmp_path):
    text = 'id,address\n1,"12, MG Road, Pune"\n2,"4, Anna Salai, Chennai"\n'
    out = load_table(write(tmp_path, "g.csv", text))
    assert out.info.delimiter == ","
    assert out.df["address"].tolist() == ["12, MG Road, Pune", "4, Anna Salai, Chennai"]


def test_large_file_is_sampled_but_duplicates_counted_over_whole_file(tmp_path):
    rows = [f"{i},city{i % 7}" for i in range(2500)] + ["5,city5"] * 3  # 3 duplicates of row 5
    out = load_table(write(tmp_path, "h.csv", "id,city\n" + "\n".join(rows) + "\n"),
                     sample_rows=1000, chunk_rows=300)
    assert out.info.total_rows == 2503
    assert out.info.sampled is True
    assert len(out.df) == out.info.sample_rows == 1000
    assert out.info.exact_duplicate_rows == 3


def test_sample_is_spread_across_file(tmp_path):
    rows = [f"{i},x" for i in range(5000)]
    out = load_table(write(tmp_path, "i.csv", "id,v\n" + "\n".join(rows) + "\n"),
                     sample_rows=500, chunk_rows=400)
    ids = out.df["id"].astype(int)
    assert ids.min() < 1000 and ids.max() > 4000   # not just the first rows


def test_excel_with_title_row_and_blank_rows(tmp_path):
    p = tmp_path / "j.xlsx"
    with pd.ExcelWriter(p) as xw:
        pd.DataFrame([["Monthly orders", None, None],
                      ["id", "city", None],
                      [1, "Pune", None],
                      [None, None, None],
                      [2, "Delhi", None]]).to_excel(xw, sheet_name="Orders", header=False, index=False)
        pd.DataFrame([["other"]]).to_excel(xw, sheet_name="Notes", header=False, index=False)
    out = load_table(p)
    assert out.info.file_format == "excel"
    assert out.info.sheets == ["Orders", "Notes"]
    assert out.info.preamble == ["Monthly orders"]
    assert out.df["id"].tolist() == ["1", "2"]
    assert out.df["city"].tolist() == ["Pune", "Delhi"]


def test_detect_encoding_falls_back_without_crashing():
    assert detect_encoding(bytes([0x81, 0x8D, 0x90])) == "latin-1"


def test_rows_with_too_few_fields_are_padded(tmp_path):
    out = load_table(write(tmp_path, "k.csv", "id,city,amount\n1,Pune,10\n2,Delhi\n3,Goa,30\n"))
    assert out.info.bad_lines == 0
    assert out.df["amount"].tolist() == ["10", "", "30"]


def test_blank_and_repeated_headers(tmp_path):
    out = load_table(write(tmp_path, "l.csv", "id,,city,city\n1,x,Pune,Pune\n"))
    assert list(out.df.columns) == ["id", "Unnamed: 1", "city", "city.1"]


def test_title_padded_with_delimiters_is_not_the_header(tmp_path):
    # Excel writes a title cell on its own row as "Sales report;;;" in a semicolon CSV.
    text = "Sales report;;;\nid;city;amount;status\n1;Pune;10;ok\n2;Delhi;20;ok\n"
    out = load_table(write(tmp_path, "m.csv", text))
    assert list(out.df.columns) == ["id", "city", "amount", "status"]
    assert out.info.preamble == ["Sales report;;;"]
    assert len(out.df) == 2
