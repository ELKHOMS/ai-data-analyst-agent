"""Create the sample datasets in ./data.

* retail_sales_sample.csv  - SYNTHETIC. Generated here with a fixed seed. It
  imitates a small Egyptian electronics/home retailer (2023-2024) and has
  deliberate problems (missing values, duplicates, inconsistent labels,
  numbers stored as text, outliers) so the cleaning features have something
  to fix. It is not real business data.
* iris.csv                 - REAL. Fisher's Iris measurements (1936), taken
  from the copy bundled with scikit-learn (public domain).
* employees_sample.xlsx / orders_sample.json - small SYNTHETIC files that
  show Excel and JSON loading.

Run:  python scripts/make_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

DATA = Path(__file__).resolve().parents[1] / "data"
RNG = np.random.default_rng(2024)

PRODUCTS = {
    "Electronics": [("Smartphone", 9500), ("Laptop", 24000), ("Headphones", 1200), ("Smartwatch", 3800)],
    "Home": [("Blender", 1800), ("Air Fryer", 3200), ("Vacuum Cleaner", 5200)],
    "Fashion": [("Sneakers", 1600), ("Jacket", 2100), ("Backpack", 900)],
    "Beauty": [("Perfume", 1400), ("Hair Dryer", 1100)],
}
REGIONS = {"Cairo": 0.34, "Giza": 0.2, "Alexandria": 0.18, "Delta": 0.14, "Upper Egypt": 0.14}
CHANNELS = {"Online": 0.55, "Store": 0.45}


def make_retail(n: int = 3000) -> pd.DataFrame:
    dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(RNG.integers(0, 730, n), unit="D")
    # Gentle growth + Ramadan/November peaks so trends are real in the data
    growth = 1 + (dates - dates.min()).days / 730 * 0.35
    cats = RNG.choice(list(PRODUCTS), n, p=[0.4, 0.25, 0.22, 0.13])
    rows = []
    for i in range(n):
        cat = cats[i]
        name, base = PRODUCTS[cat][RNG.integers(len(PRODUCTS[cat]))]
        month = dates[i].month
        season = 1.25 if month in (3, 4, 11) else 1.0
        qty = int(max(1, RNG.poisson(1.6 * season * growth[i])))
        price = round(base * RNG.uniform(0.9, 1.1), 2)
        discount = float(RNG.choice([0, 0, 0, 0.05, 0.1, 0.15]))
        rows.append(
            {
                "Order ID": f"ORD-{100000 + i}",
                "Order Date": dates[i].strftime("%Y-%m-%d"),
                "Customer ID": f"C{RNG.integers(1, 900):04d}",
                "Region": RNG.choice(list(REGIONS), p=list(REGIONS.values())),
                "Channel": RNG.choice(list(CHANNELS), p=list(CHANNELS.values())),
                "Category": cat,
                "Product": name,
                "Unit Price": price,
                "Quantity": qty,
                "Discount": discount,
                "Revenue": round(price * qty * (1 - discount), 2),
                "Customer Age": int(np.clip(RNG.normal(33, 9), 18, 70)),
                "Rating": float(RNG.choice([1, 2, 3, 4, 5], p=[0.04, 0.06, 0.18, 0.37, 0.35])),
            }
        )
    df = pd.DataFrame(rows).sort_values("Order Date").reset_index(drop=True)

    # --- deliberate data problems ---------------------------------------
    idx = RNG.choice(len(df), 120, replace=False)
    df.loc[idx[:60], "Customer Age"] = np.nan
    df.loc[idx[60:100], "Rating"] = np.nan
    df.loc[idx[100:], "Region"] = None
    df["Region"] = df["Region"].astype(object)
    for j in RNG.choice(len(df), 70, replace=False):  # case / spacing variants
        if isinstance(df.at[j, "Region"], str):
            df.at[j, "Region"] = RNG.choice(
                [df.at[j, "Region"].lower(), df.at[j, "Region"].upper(), " " + df.at[j, "Region"] + " "]
            )
    df["Unit Price"] = df["Unit Price"].astype(object)
    for j in RNG.choice(len(df), 40, replace=False):  # numbers stored as text
        df.at[j, "Unit Price"] = f"{float(df.at[j, 'Unit Price']):,.2f}"
    for j in RNG.choice(len(df), 8, replace=False):  # data-entry outliers
        df.at[j, "Quantity"] = int(df.at[j, "Quantity"]) * 40
        df.at[j, "Revenue"] = round(df.at[j, "Revenue"] * 40, 2)
    df.loc[RNG.choice(len(df), 15, replace=False), "Channel"] = "N/A"
    dups = df.sample(25, random_state=1)
    return pd.concat([df, dups]).sample(frac=1, random_state=7).reset_index(drop=True)


def make_employees(n: int = 150) -> pd.DataFrame:
    depts = ["Data", "Engineering", "Sales", "HR", "Finance"]
    d = RNG.choice(depts, n)
    years = RNG.integers(0, 15, n)
    base = {"Data": 22000, "Engineering": 26000, "Sales": 15000, "HR": 13000, "Finance": 18000}
    salary = [round(base[x] * (1 + 0.06 * y) * RNG.uniform(0.85, 1.15), -2) for x, y in zip(d, years)]
    return pd.DataFrame(
        {
            "employee_id": [f"E{i:03d}" for i in range(n)],
            "department": d,
            "years_experience": years,
            "monthly_salary_egp": salary,
            "remote": RNG.choice(["Yes", "No"], n),
            "performance_score": np.round(RNG.uniform(2.5, 5, n), 1),
        }
    )


def main() -> None:
    DATA.mkdir(exist_ok=True)
    make_retail().to_csv(DATA / "retail_sales_sample.csv", index=False)
    iris = load_iris(as_frame=True)
    frame = iris.frame.rename(columns=lambda c: c.replace(" (cm)", "_cm").replace(" ", "_"))
    frame["species"] = frame["target"].map(dict(enumerate(iris.target_names)))
    frame.drop(columns="target").to_csv(DATA / "iris.csv", index=False)
    make_employees().to_excel(DATA / "employees_sample.xlsx", index=False, sheet_name="employees")
    orders = make_retail(200)[["Order ID", "Order Date", "Region", "Product", "Quantity", "Revenue"]]
    orders.to_json(DATA / "orders_sample.json", orient="records", indent=1)
    print("Sample data written to", DATA)


if __name__ == "__main__":
    main()
