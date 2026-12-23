import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def retail_raw():
    from analyst.loader import load_path

    return load_path(DATA / "retail_sales_sample.csv").df


@pytest.fixture(scope="session")
def retail_clean(retail_raw):
    from analyst.cleaning import clean_dataframe

    return clean_dataframe(retail_raw)[0]


@pytest.fixture(scope="session")
def agent(retail_clean):
    from analyst.nlq import DataAnalystAgent

    return DataAnalystAgent(retail_clean)


@pytest.fixture()
def tiny():
    return pd.DataFrame(
        {
            "City": ["Cairo", "cairo ", "Giza", "Giza", "Alex", None, "Giza"],
            "Sales": ["1,000", "2000", "300", "300", "N/A", "50", "300"],
            "Date": ["2024-01-01", "2024-01-15", "2024-02-01", "2024-02-01", "2024-03-01", "2024-03-05", "2024-02-01"],
            "Units": [10, 20, 3, 3, 0, 1, 3],
        }
    )
