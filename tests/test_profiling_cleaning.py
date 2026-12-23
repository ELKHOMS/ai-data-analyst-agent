import pandas as pd

from analyst.cleaning import CleaningOptions, clean_dataframe, snake_case
from analyst.profiling import BOOLEAN, CATEGORICAL, DATETIME, IDENTIFIER, NUMERIC, infer_semantic_type, profile_dataset


def test_semantic_types(retail_raw):
    types = profile_dataset(retail_raw).types()
    assert types["Order ID"] == IDENTIFIER
    assert types["Customer ID"] == IDENTIFIER
    assert types["Order Date"] == DATETIME
    assert types["Unit Price"] == NUMERIC  # stored partly as text "1,234.00"
    assert types["Region"] == CATEGORICAL
    assert types["Revenue"] == NUMERIC


def test_boolean_detection():
    assert infer_semantic_type(pd.Series(["Yes", "No", "yes"]), "remote") == BOOLEAN
    assert infer_semantic_type(pd.Series([0, 1, 1, 0]), "flag") == BOOLEAN


def test_quality_score_bounds_and_parts(retail_raw):
    q = profile_dataset(retail_raw).quality
    assert 0 <= q["score"] <= 100
    assert set(q["parts"]) == {"completeness", "uniqueness", "validity", "consistency"}
    assert "Region" in q["inconsistent_columns"]


def test_clean_fixes_known_problems(retail_raw):
    clean, log = clean_dataframe(retail_raw)
    assert clean.duplicated().sum() == 0
    assert len(clean) == 3000  # 25 injected duplicates removed
    assert set(clean["region"].unique()) <= {"Cairo", "Giza", "Alexandria", "Delta", "Upper Egypt", "Unknown"}
    assert pd.api.types.is_numeric_dtype(clean["unit_price"])
    assert pd.api.types.is_datetime64_any_dtype(clean["order_date"])
    assert clean.isna().sum().sum() == 0
    steps = set(log.to_frame()["step"])
    assert {"Rename columns", "Remove duplicates", "Fix type", "Unify labels", "Fill missing"} <= steps
    # original is untouched
    assert "Order ID" in retail_raw.columns


def test_clean_small_frame(tiny):
    clean, log = clean_dataframe(tiny, CleaningOptions(numeric_fill="none", categorical_fill="none"))
    assert clean["city"].dropna().tolist().count("Cairo") == 2
    assert clean["sales"].isna().sum() == 1  # "N/A" became missing
    assert clean["sales"].max() == 2000
    assert len(clean) == 5  # two duplicate rows of Giza dropped


def test_snake_case():
    assert snake_case("Order Date") == "order_date"
    assert snake_case("TotalPrice ($)") == "total_price"
    assert snake_case("  ") == "column"


def test_main_measure(retail_clean):
    assert profile_dataset(retail_clean).main_measure() == "revenue"
