"""Dataset profiling: semantic column types, missing values, statistics and a
data quality score.

Everything here is computed from the actual values in the DataFrame. The
semantic type is a little richer than the pandas dtype, because a column
stored as text can really hold numbers or dates, and an integer column can
really be an ID.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NUMERIC = "numeric"
CATEGORICAL = "categorical"
DATETIME = "datetime"
BOOLEAN = "boolean"
TEXT = "text"
IDENTIFIER = "identifier"

_TRUE_FALSE = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}


def _share_parsable_numeric(s: pd.Series) -> float:
    cleaned = (
        s.astype(str)
        .str.strip()
        .str.replace(r"[,\s$€£%]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
    )
    non_null = cleaned.dropna()
    if non_null.empty:
        return 0.0
    return float(pd.to_numeric(non_null, errors="coerce").notna().mean())


def _share_parsable_datetime(s: pd.Series) -> float:
    non_null = s.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return 0.0
    sample = non_null.head(500)
    # Pure numbers like "2023" or "15" should not count as dates.
    if pd.to_numeric(sample, errors="coerce").notna().mean() > 0.5:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def infer_semantic_type(s: pd.Series, name: str = "") -> str:
    """Return one of numeric, categorical, datetime, boolean, text, identifier."""
    non_null = s.dropna()
    n = len(non_null)
    if pd.api.types.is_bool_dtype(s):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(s):
        return DATETIME
    lname = name.lower()
    unique_ratio = non_null.nunique() / n if n else 0.0
    looks_like_id_name = lname == "id" or lname.endswith(("_id", " id", "id_")) or lname.startswith("id_")

    if pd.api.types.is_numeric_dtype(s):
        uniques = set(pd.unique(non_null))
        if uniques and uniques <= {0, 1} and len(uniques) == 2:
            return BOOLEAN
        if looks_like_id_name and unique_ratio > 0.95:
            return IDENTIFIER
        if (
            pd.api.types.is_integer_dtype(s)
            and unique_ratio == 1.0
            and n > 50
            and non_null.is_monotonic_increasing
            and (non_null.diff().dropna() == 1).all()
        ):
            return IDENTIFIER  # a running row number
        return NUMERIC

    # object / string column
    if n == 0:
        return TEXT
    lowered = non_null.astype(str).str.strip().str.lower()
    if lowered.nunique() <= 2 and set(lowered.unique()) <= _TRUE_FALSE:
        return BOOLEAN
    if _share_parsable_numeric(non_null) >= 0.9:
        return NUMERIC
    if _share_parsable_datetime(non_null) >= 0.9:
        return DATETIME
    if looks_like_id_name and (unique_ratio > 0.95 or non_null.nunique() > 50):
        return IDENTIFIER
    avg_len = lowered.str.len().mean()
    if non_null.nunique() <= max(30, 0.05 * n) or (unique_ratio < 0.5 and avg_len < 40):
        return CATEGORICAL
    if unique_ratio > 0.95 and avg_len < 40:
        return IDENTIFIER
    return TEXT


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    semantic_type: str
    count: int
    missing: int
    missing_pct: float
    unique: int
    stats: dict = field(default_factory=dict)
    top_values: list[tuple[str, int]] = field(default_factory=list)

    def as_row(self) -> dict:
        return {
            "column": self.name,
            "type": self.semantic_type,
            "dtype": self.dtype,
            "non_null": self.count,
            "missing": self.missing,
            "missing_%": round(self.missing_pct, 2),
            "unique": self.unique,
        }


@dataclass
class DatasetProfile:
    rows: int
    columns: int
    memory_mb: float
    duplicate_rows: int
    total_missing: int
    missing_pct: float
    column_profiles: list[ColumnProfile]
    quality: dict

    def types(self) -> dict[str, str]:
        return {c.name: c.semantic_type for c in self.column_profiles}

    def columns_of(self, *semantic_types: str) -> list[str]:
        return [c.name for c in self.column_profiles if c.semantic_type in semantic_types]

    def main_measure(self) -> str | None:
        """The numeric column most likely to be 'the' business measure.

        Non-negative columns with the largest total win (revenue beats
        rating), and names like revenue/sales/amount get priority.
        """
        nums = [c for c in self.column_profiles if c.semantic_type == NUMERIC and c.stats]
        if not nums:
            return None
        keywords = ("revenue", "sales", "amount", "total", "profit", "price", "value", "income")

        def key(c: ColumnProfile):
            name_hit = any(k in c.name.lower() for k in keywords)
            nonneg = c.stats.get("min", 0) >= 0
            total = abs(c.stats.get("mean", 0)) * c.count
            return (name_hit, nonneg, total)

        return max(nums, key=key).name

    def numeric_by_importance(self) -> list[str]:
        main = self.main_measure()
        rest = [c for c in self.columns_of(NUMERIC) if c != main]
        return ([main] if main else []) + rest

    def summary_table(self) -> pd.DataFrame:
        return pd.DataFrame([c.as_row() for c in self.column_profiles])


def coerce_numeric(s: pd.Series) -> pd.Series:
    """Turn strings like '1,200', '$35.5' or '12%' into numbers."""
    if pd.api.types.is_numeric_dtype(s):
        return s
    cleaned = s.astype("string").str.strip().str.replace(r"[,\s$€£%]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def coerce_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def profile_column(s: pd.Series, semantic_type: str | None = None) -> ColumnProfile:
    semantic_type = semantic_type or infer_semantic_type(s, str(s.name))
    n = len(s)
    missing = int(s.isna().sum())
    stats: dict = {}
    top: list[tuple[str, int]] = []
    if semantic_type == NUMERIC:
        x = coerce_numeric(s).dropna()
        if not x.empty:
            q1, q3 = x.quantile([0.25, 0.75])
            stats = {
                "mean": float(x.mean()),
                "std": float(x.std()) if len(x) > 1 else 0.0,
                "min": float(x.min()),
                "25%": float(q1),
                "median": float(x.median()),
                "75%": float(q3),
                "max": float(x.max()),
                "skew": float(x.skew()) if len(x) > 2 else 0.0,
                "zeros": int((x == 0).sum()),
                "negatives": int((x < 0).sum()),
            }
    elif semantic_type == DATETIME:
        x = coerce_datetime(s).dropna()
        if not x.empty:
            stats = {"min": x.min(), "max": x.max(), "span_days": int((x.max() - x.min()).days)}
    if semantic_type in (CATEGORICAL, BOOLEAN, TEXT, IDENTIFIER):
        vc = s.dropna().astype(str).value_counts().head(10)
        top = [(str(k), int(v)) for k, v in vc.items()]
        if semantic_type != IDENTIFIER and len(vc):
            stats = {"mode": str(vc.index[0]), "mode_share": float(vc.iloc[0] / max(n - missing, 1))}
    return ColumnProfile(
        name=str(s.name),
        dtype=str(s.dtype),
        semantic_type=semantic_type,
        count=n - missing,
        missing=missing,
        missing_pct=100.0 * missing / n if n else 0.0,
        unique=int(s.nunique(dropna=True)),
        stats=stats,
        top_values=top,
    )


def quality_score(df: pd.DataFrame, profiles: list[ColumnProfile]) -> dict:
    """A 0-100 score from four checks, each worth up to 25 points.

    * completeness  - share of non-missing cells
    * uniqueness    - share of rows that are not exact duplicates
    * validity      - share of values in text-stored numeric/date columns that parse
    * consistency   - share of categorical columns without case/whitespace variants
    """
    cells = df.size or 1
    completeness = 1 - df.isna().sum().sum() / cells
    uniqueness = 1 - (df.duplicated().sum() / len(df) if len(df) else 0)

    validity_scores = []
    for p in profiles:
        col = df[p.name]
        if p.semantic_type == NUMERIC and not pd.api.types.is_numeric_dtype(col):
            validity_scores.append(_share_parsable_numeric(col))
        elif p.semantic_type == DATETIME and not pd.api.types.is_datetime64_any_dtype(col):
            validity_scores.append(_share_parsable_datetime(col))
    validity = float(np.mean(validity_scores)) if validity_scores else 1.0

    cat_cols = [p.name for p in profiles if p.semantic_type == CATEGORICAL]
    inconsistent = []
    for c in cat_cols:
        vals = df[c].dropna().astype(str)
        if vals.nunique() != vals.str.strip().str.lower().nunique():
            inconsistent.append(c)
    consistency = 1 - (len(inconsistent) / len(cat_cols) if cat_cols else 0)

    parts = {
        "completeness": round(float(25 * completeness), 1),
        "uniqueness": round(float(25 * uniqueness), 1),
        "validity": round(25 * validity, 1),
        "consistency": round(25 * consistency, 1),
    }
    score = round(float(sum(parts.values())), 1)
    grade = "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 65 else "D" if score >= 50 else "F"
    return {"score": score, "grade": grade, "parts": parts, "inconsistent_columns": inconsistent}


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    profiles = [profile_column(df[c]) for c in df.columns]
    total_missing = int(df.isna().sum().sum())
    return DatasetProfile(
        rows=len(df),
        columns=df.shape[1],
        memory_mb=round(df.memory_usage(deep=True).sum() / 1024**2, 3),
        duplicate_rows=int(df.duplicated().sum()),
        total_missing=total_missing,
        missing_pct=100.0 * total_missing / (df.size or 1),
        column_profiles=profiles,
        quality=quality_score(df, profiles),
    )
