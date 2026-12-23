import json

import pytest
from conftest import DATA

from analyst.loader import DataLoadError, excel_sheet_names, load_bytes, load_path


def test_load_csv_sample():
    ds = load_path(DATA / "retail_sales_sample.csv")
    assert ds.file_format == "csv"
    assert len(ds.df) == 3025 and "Revenue" in ds.df.columns


def test_load_semicolon_csv_and_arabic_encoding():
    text = "name;amount\nأحمد;10\nمنى;20\n"
    ds = load_bytes(text.encode("cp1256"), "x.csv")
    assert list(ds.df.columns) == ["name", "amount"]
    assert ds.df["amount"].sum() == 30


def test_load_excel_and_sheets():
    raw = (DATA / "employees_sample.xlsx").read_bytes()
    assert excel_sheet_names(raw) == ["employees"]
    ds = load_bytes(raw, "employees_sample.xlsx")
    assert ds.file_format == "excel" and ds.sheet == "employees" and len(ds.df) == 150


def test_load_json_records_wrapper_and_lines():
    records = [{"a": 1, "b": {"c": 2}}, {"a": 3, "b": {"c": 4}}]
    ds = load_bytes(json.dumps({"data": records}).encode(), "r.json")
    assert list(ds.df.columns) == ["a", "b.c"]
    lines = "\n".join(json.dumps(r) for r in records).encode()
    assert len(load_bytes(lines, "r.json").df) == 2


@pytest.mark.parametrize(
    "raw,name,msg",
    [
        (b"", "a.csv", "empty"),
        (b"a,b\n1,2", "a.pdf", "Unsupported"),
        (b"{not json", "a.json", "Invalid JSON"),
        (b",,\n,,\n", "a.csv", "No data"),
    ],
)
def test_load_errors(raw, name, msg):
    with pytest.raises(DataLoadError, match=msg):
        load_bytes(raw, name)


def test_blank_rows_and_columns_dropped():
    ds = load_bytes(b"a,b,c\n1,,x\n,,\n2,,y\n", "t.csv")
    assert list(ds.df.columns) == ["a", "c"] and len(ds.df) == 2
