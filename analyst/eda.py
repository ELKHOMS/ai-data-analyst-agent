"""Exploratory analysis: outliers, anomalies, correlations, trends and
plain-language insights. Every insight sentence is built from numbers
computed on the dataset; nothing is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .profiling import CATEGORICAL, DATETIME, NUMERIC, DatasetProfile, coerce_datetime, coerce_numeric


# ---------------------------------------------------------------- outliers
def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    x = coerce_numeric(s)
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=s.index)
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


def zscore_outliers(s: pd.Series, threshold: float = 3.0) -> pd.Series:
    x = coerce_numeric(s)
    std = x.std()
    if pd.isna(std) or std == 0:
        return pd.Series(False, index=s.index)
    return ((x - x.mean()).abs() / std) > threshold


def outlier_summary(df: pd.DataFrame, numeric_cols: list[str], method: str = "iqr") -> pd.DataFrame:
    rows = []
    for c in numeric_cols:
        mask = iqr_outliers(df[c]) if method == "iqr" else zscore_outliers(df[c])
        x = coerce_numeric(df[c])
        n = int(mask.sum())
        rows.append(
            {
                "column": c,
                "outliers": n,
                "share_%": round(100 * n / max(x.notna().sum(), 1), 2),
                "min_outlier": float(x[mask].min()) if n else None,
                "max_outlier": float(x[mask].max()) if n else None,
            }
        )
    return pd.DataFrame(rows).sort_values("outliers", ascending=False, ignore_index=True) if rows else pd.DataFrame()


def detect_anomalies(
    df: pd.DataFrame, numeric_cols: list[str], contamination: float = 0.02, random_state: int = 42
) -> pd.DataFrame:
    """Multivariate anomalies with Isolation Forest.

    Returns the anomalous rows with an ``anomaly_score`` column (higher means
    more unusual). Needs at least two numeric columns and 30 complete rows.
    """
    if len(numeric_cols) < 1:
        return pd.DataFrame()
    X = df[numeric_cols].apply(coerce_numeric)
    X = X.dropna()
    if len(X) < 30:
        return pd.DataFrame()
    scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(contamination=contamination, random_state=random_state)
    labels = model.fit_predict(scaled)
    scores = -model.score_samples(scaled)
    result = df.loc[X.index[labels == -1]].copy()
    result["anomaly_score"] = np.round(scores[labels == -1], 4)
    return result.sort_values("anomaly_score", ascending=False)


# ------------------------------------------------------------ correlation
def correlation_matrix(df: pd.DataFrame, numeric_cols: list[str], method: str = "pearson") -> pd.DataFrame:
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    return df[numeric_cols].apply(coerce_numeric).corr(method=method)


def strong_correlations(corr: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    if corr.empty:
        return pd.DataFrame(columns=["column_a", "column_b", "r", "strength"])
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(r) >= threshold:
                strength = "very strong" if abs(r) >= 0.8 else "strong" if abs(r) >= 0.6 else "moderate"
                pairs.append({"column_a": cols[i], "column_b": cols[j], "r": round(float(r), 3), "strength": strength})
    out = pd.DataFrame(pairs, columns=["column_a", "column_b", "r", "strength"])
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ----------------------------------------------------------------- trends
@dataclass
class Trend:
    date_col: str
    value_col: str
    freq: str
    series: pd.Series  # aggregated sum per period
    slope_per_period: float
    p_value: float
    pct_change: float  # last full period vs first period
    direction: str


def _pick_freq(dates: pd.Series) -> str:
    span = (dates.max() - dates.min()).days
    if span > 365 * 3:
        return "QE"
    if span > 90:
        return "ME"
    if span > 21:
        return "W"
    return "D"


def detect_trend(df: pd.DataFrame, date_col: str, value_col: str, agg: str = "sum") -> Trend | None:
    dates = coerce_datetime(df[date_col])
    values = coerce_numeric(df[value_col])
    frame = pd.DataFrame({"d": dates, "v": values}).dropna()
    if len(frame) < 10 or frame["d"].nunique() < 3:
        return None
    freq = _pick_freq(frame["d"])
    series = frame.set_index("d")["v"].resample(freq).agg(agg)
    if agg == "sum":
        series = series[series.index <= frame["d"].max()]
    series = series.dropna()
    if len(series) < 3:
        return None
    x = np.arange(len(series))
    res = sps.linregress(x, series.values)
    first, last = series.iloc[0], series.iloc[-1]
    pct = float((last - first) / abs(first) * 100) if first else float("nan")
    if res.pvalue < 0.05:
        direction = "upward" if res.slope > 0 else "downward"
    else:
        direction = "no clear"
    return Trend(date_col, value_col, freq, series, float(res.slope), float(res.pvalue), pct, direction)


# --------------------------------------------------------------- insights
_FREQ_WORD = {"D": "day", "W": "week", "ME": "month", "QE": "quarter"}


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    ax = abs(x)
    if ax >= 1e9:
        return f"{x / 1e9:.2f}B"
    if ax >= 1e6:
        return f"{x / 1e6:.2f}M"
    if ax >= 1e4:
        return f"{x / 1e3:.1f}K"
    if ax >= 100:
        return f"{x:,.0f}"
    return f"{x:,.2f}"


def generate_insights(df: pd.DataFrame, profile: DatasetProfile, max_items: int = 12) -> list[dict]:
    """Return a list of {category, text, importance} built from real values."""
    insights: list[dict] = []
    num = profile.numeric_by_importance()
    cat = [c for c in profile.columns_of(CATEGORICAL) if df[c].nunique() <= 50]
    dt = profile.columns_of(DATETIME)

    q = profile.quality
    insights.append(
        {
            "category": "Quality",
            "importance": 3,
            "text": f"Data quality score is {q['score']}/100 (grade {q['grade']}). "
            f"{profile.total_missing:,} missing cells ({profile.missing_pct:.1f}%) "
            f"and {profile.duplicate_rows:,} duplicate rows.",
        }
    )

    worst = sorted(profile.column_profiles, key=lambda c: c.missing_pct, reverse=True)
    if worst and worst[0].missing_pct >= 5:
        insights.append(
            {
                "category": "Quality",
                "importance": 2,
                "text": f"'{worst[0].name}' is missing {worst[0].missing_pct:.1f}% of its values; "
                "results that use it rest on fewer rows.",
            }
        )

    for c in profile.column_profiles:
        if c.semantic_type == NUMERIC and c.stats and abs(c.stats.get("skew", 0)) >= 1.5:
            side = "right" if c.stats["skew"] > 0 else "left"
            insights.append(
                {
                    "category": "Distribution",
                    "importance": 1,
                    "text": f"'{c.name}' is strongly {side}-skewed (skew {c.stats['skew']:.2f}): "
                    f"median {_fmt(c.stats['median'])} vs mean {_fmt(c.stats['mean'])}, "
                    "so the median is the better 'typical' value.",
                }
            )

    corr = strong_correlations(correlation_matrix(df, num), threshold=0.6)
    for _, r in corr.head(3).iterrows():
        sign = "rise together" if r["r"] > 0 else "move in opposite directions"
        insights.append(
            {
                "category": "Correlation",
                "importance": 2,
                "text": f"'{r['column_a']}' and '{r['column_b']}' {sign} (r = {r['r']:.2f}, {r['strength']}). "
                "Correlation alone does not prove cause.",
            }
        )

    if cat and num:
        target = num[0]
        for c in cat[:3]:
            grp = (
                df.groupby(c, observed=True)[target]
                .apply(lambda s: coerce_numeric(s).sum())
                .sort_values(ascending=False)
            )
            if len(grp) >= 2 and grp.sum() > 0:
                share = grp.iloc[0] / grp.sum() * 100
                insights.append(
                    {
                        "category": "Segments",
                        "importance": 2,
                        "text": f"By '{c}', '{grp.index[0]}' leads '{target}' with {_fmt(grp.iloc[0])} "
                        f"({share:.1f}% of the total); '{grp.index[-1]}' is lowest with {_fmt(grp.iloc[-1])}.",
                    }
                )

    if dt and num:
        date_col = dt[0]
        for v in num[:3]:
            tr = detect_trend(df, date_col, v)
            if tr is None:
                continue
            word = _FREQ_WORD.get(tr.freq, "period")
            if tr.direction == "no clear":
                text = f"No statistically clear trend in '{v}' per {word} over '{date_col}' (p = {tr.p_value:.2f})."
            else:
                text = (
                    f"'{v}' shows an {tr.direction} trend per {word}: about {_fmt(tr.slope_per_period)} "
                    f"per {word} (p = {tr.p_value:.3f}); first vs last {word}: {tr.pct_change:+.1f}%."
                )
            insights.append({"category": "Trend", "importance": 2 if tr.direction != "no clear" else 1, "text": text})

    out_tbl = outlier_summary(df, num)
    if not out_tbl.empty and out_tbl.iloc[0]["outliers"] > 0:
        r = out_tbl.iloc[0]
        insights.append(
            {
                "category": "Outliers",
                "importance": 1,
                "text": f"'{r['column']}' has {int(r['outliers'])} outliers by the IQR rule "
                f"({r['share_%']}% of values), ranging {_fmt(r['min_outlier'])} to {_fmt(r['max_outlier'])}.",
            }
        )

    insights.sort(key=lambda d: -d["importance"])
    return insights[:max_items]
