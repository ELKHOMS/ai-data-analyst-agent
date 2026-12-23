"""A transparent cleaning pipeline.

Every step records what it changed (``CleaningLog``) so the user can see and
undo decisions. Nothing is changed silently: the original DataFrame is never
modified in place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .profiling import (
    BOOLEAN,
    CATEGORICAL,
    DATETIME,
    NUMERIC,
    TEXT,
    coerce_datetime,
    coerce_numeric,
    infer_semantic_type,
)

_BOOL_MAP = {
    "true": True,
    "yes": True,
    "y": True,
    "t": True,
    "1": True,
    "false": False,
    "no": False,
    "n": False,
    "f": False,
    "0": False,
}
_NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "missing"}


@dataclass
class CleaningOptions:
    standardize_column_names: bool = True
    trim_whitespace: bool = True
    normalize_null_tokens: bool = True
    fix_types: bool = True
    unify_category_case: bool = True
    drop_duplicates: bool = True
    drop_empty_columns_threshold: float = 0.95  # drop columns missing more than this share
    numeric_fill: str = "median"  # "median", "mean", "zero", "none"
    categorical_fill: str = "unknown"  # "unknown", "mode", "none"
    drop_rows_missing_threshold: float | None = None  # e.g. 0.5 drops rows half empty


@dataclass
class CleaningLog:
    steps: list[dict] = field(default_factory=list)

    def add(self, step: str, detail: str, affected: int = 0) -> None:
        self.steps.append({"step": step, "detail": detail, "affected": int(affected)})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "detail", "affected"])


def snake_case(name: str) -> str:
    name = re.sub(r"[^\w]+", "_", str(name).strip(), flags=re.UNICODE)
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    name = re.sub(r"_+", "_", name).strip("_").lower()
    return name or "column"


def _unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


def clean_dataframe(df: pd.DataFrame, options: CleaningOptions | None = None) -> tuple[pd.DataFrame, CleaningLog]:
    opts = options or CleaningOptions()
    log = CleaningLog()
    out = df.copy()

    if opts.standardize_column_names:
        new = _unique_names([snake_case(c) for c in out.columns])
        renamed = sum(a != b for a, b in zip(out.columns, new))
        out.columns = new
        if renamed:
            log.add("Rename columns", "Converted column names to snake_case", renamed)

    obj_cols = [c for c in out.columns if out[c].dtype == object or pd.api.types.is_string_dtype(out[c])]

    if opts.trim_whitespace and obj_cols:
        changed = 0
        for c in obj_cols:
            s = out[c]
            mask = s.notna()
            stripped = s[mask].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
            changed += int((stripped != s[mask].astype(str)).sum())
            out.loc[mask, c] = stripped
        if changed:
            log.add("Trim whitespace", "Removed leading/trailing and repeated spaces", changed)

    if opts.normalize_null_tokens and obj_cols:
        changed = 0
        for c in obj_cols:
            mask = out[c].notna() & out[c].astype(str).str.strip().str.lower().isin(_NULL_TOKENS)
            changed += int(mask.sum())
            out.loc[mask, c] = np.nan
        if changed:
            log.add("Null tokens", "Turned placeholders like 'N/A', '-', 'null' into missing values", changed)

    if opts.drop_empty_columns_threshold is not None:
        share = out.isna().mean()
        empty = share[share > opts.drop_empty_columns_threshold].index.tolist()
        if empty:
            out = out.drop(columns=empty)
            log.add("Drop columns", f"Dropped mostly-empty columns: {', '.join(empty)}", len(empty))

    types = {c: infer_semantic_type(out[c], c) for c in out.columns}

    if opts.fix_types:
        for c, t in types.items():
            s = out[c]
            if t == NUMERIC and not pd.api.types.is_numeric_dtype(s):
                before_missing = s.isna().sum()
                out[c] = coerce_numeric(s)
                lost = int(out[c].isna().sum() - before_missing)
                log.add(
                    "Fix type",
                    f"'{c}' converted to number" + (f" ({lost} unparsable values set to missing)" if lost else ""),
                    int(s.notna().sum()),
                )
            elif t == DATETIME and not pd.api.types.is_datetime64_any_dtype(s):
                before_missing = s.isna().sum()
                out[c] = coerce_datetime(s)
                lost = int(out[c].isna().sum() - before_missing)
                log.add(
                    "Fix type",
                    f"'{c}' converted to date" + (f" ({lost} unparsable values set to missing)" if lost else ""),
                    int(s.notna().sum()),
                )
            elif t == BOOLEAN and not pd.api.types.is_bool_dtype(s) and not pd.api.types.is_numeric_dtype(s):
                mapped = s.astype(str).str.strip().str.lower().map(_BOOL_MAP)
                out[c] = mapped.where(s.notna()).astype("boolean")
                log.add("Fix type", f"'{c}' converted to true/false", int(s.notna().sum()))

    if opts.unify_category_case:
        for c, t in types.items():
            if t != CATEGORICAL or not (out[c].dtype == object or pd.api.types.is_string_dtype(out[c])):
                continue
            s = out[c]
            key = s.dropna().astype(str).str.strip().str.lower()
            if key.nunique() == s.dropna().nunique():
                continue
            # Use the most frequent spelling of each variant as the canonical label.
            canonical = (
                pd.DataFrame({"raw": s.dropna().astype(str), "key": key})
                .groupby("key")["raw"]
                .agg(lambda v: v.value_counts().index[0])
            )
            new = s.where(s.isna(), s.astype(str).str.strip().str.lower().map(canonical))
            changed = int((new.fillna("§") != s.fillna("§")).sum())
            out[c] = new
            log.add("Unify labels", f"'{c}': merged spelling variants (e.g. case differences)", changed)

    if opts.drop_duplicates:
        dups = int(out.duplicated().sum())
        if dups:
            out = out.drop_duplicates().reset_index(drop=True)
            log.add("Remove duplicates", "Removed exact duplicate rows", dups)

    if opts.drop_rows_missing_threshold is not None:
        mask = out.isna().mean(axis=1) > opts.drop_rows_missing_threshold
        if mask.any():
            out = out[~mask].reset_index(drop=True)
            log.add(
                "Drop rows",
                f"Dropped rows with more than {opts.drop_rows_missing_threshold:.0%} missing",
                int(mask.sum()),
            )

    for c in out.columns:
        missing = int(out[c].isna().sum())
        if not missing:
            continue
        t = infer_semantic_type(out[c], c)
        if t == NUMERIC and opts.numeric_fill != "none" and pd.api.types.is_numeric_dtype(out[c]):
            value = {"median": out[c].median(), "mean": out[c].mean(), "zero": 0}[opts.numeric_fill]
            if pd.isna(value):
                continue
            out[c] = out[c].fillna(value)
            log.add("Fill missing", f"'{c}': filled {missing} missing with {opts.numeric_fill} ({value:,.4g})", missing)
        elif t in (CATEGORICAL, TEXT) and opts.categorical_fill != "none":
            if opts.categorical_fill == "mode" and out[c].notna().any():
                value = out[c].mode().iloc[0]
            else:
                value = "Unknown"
            out[c] = out[c].fillna(value)
            log.add("Fill missing", f"'{c}': filled {missing} missing with '{value}'", missing)

    return out, log
