"""Chart recommendations and Plotly figure builders.

``recommend_charts`` looks at column types and cardinality and proposes the
charts that make sense for the dataset, each with a short reason. ``build``
turns a recommendation into a Plotly figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .eda import _pick_freq, correlation_matrix
from .profiling import CATEGORICAL, DATETIME, NUMERIC, DatasetProfile, coerce_datetime, coerce_numeric

PALETTE = ["#2563eb", "#f97316", "#10b981", "#a855f7", "#ef4444", "#0ea5e9", "#eab308", "#64748b"]
TEMPLATE = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE
px.defaults.template = TEMPLATE
_PREFIX = {
    "sum_": "total ",
    "avg_": "average ",
    "max_": "maximum ",
    "min_": "minimum ",
    "median_": "median ",
    "stddev_": "std. dev. of ",
    "distinct_": "distinct ",
}


def pretty(name: str) -> str:
    """'sum_revenue' -> 'Total revenue', 'row_count' -> 'Rows'."""
    name = str(name)
    if name == "row_count":
        return "Rows"
    for p, w in _PREFIX.items():
        if name.startswith(p):
            name = w + name[len(p) :]
            break
    name = name.replace("_", " ").strip()
    return name[:1].upper() + name[1:]


@dataclass
class ChartSpec:
    kind: str
    title: str
    reason: str
    x: str | None = None
    y: str | None = None
    color: str | None = None
    params: dict = field(default_factory=dict)


def _style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=title, x=0.01, font=dict(size=16)),
        colorway=PALETTE,
        margin=dict(l=40, r=20, t=60, b=40),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13),
        legend_title_text="",
    )
    return fig


def recommend_charts(df: pd.DataFrame, profile: DatasetProfile, limit: int = 8) -> list[ChartSpec]:
    num = profile.columns_of(NUMERIC)
    cat = [c for c in profile.columns_of(CATEGORICAL) if 2 <= df[c].nunique() <= 30]
    dt = profile.columns_of(DATETIME)
    specs: list[ChartSpec] = []

    # Pick the "main measure": the numeric column with the largest total (revenue-like).
    measure = profile.main_measure()
    num = profile.numeric_by_importance()

    if dt and measure:
        specs.append(
            ChartSpec(
                "line",
                f"{pretty(measure)} over time",
                "A date column plus a measure: a line shows the trend.",
                x=dt[0],
                y=measure,
            )
        )
    if cat and measure:
        specs.append(
            ChartSpec(
                "bar",
                f"Total {measure.replace('_', ' ')} by {cat[0].replace('_', ' ')}",
                "Comparing a measure across a few categories: a sorted bar chart.",
                x=cat[0],
                y=measure,
            )
        )
    if cat:
        c = min(cat, key=lambda c: df[c].nunique())
        if df[c].nunique() <= 6:
            specs.append(
                ChartSpec("pie", f"Share of rows by {c}", "Few categories: a donut shows each share of the whole.", x=c)
            )
    for c in num[:3]:
        specs.append(
            ChartSpec(
                "histogram", f"Distribution of {c}", "A numeric column: a histogram shows its spread and skew.", x=c
            )
        )
    if len(num) >= 3:
        specs.append(
            ChartSpec(
                "heatmap",
                "Correlation between numeric columns",
                "Several numeric columns: a heatmap shows which ones move together.",
            )
        )
    if len(num) >= 2:
        corr = correlation_matrix(df, num).abs()
        corr = corr.where(
            ~pd.DataFrame(
                [[i >= j for j in range(len(corr))] for i in range(len(corr))], index=corr.index, columns=corr.columns
            )
        )
        stacked = corr.stack()
        if not stacked.empty:
            a, b = stacked.idxmax()
            specs.append(
                ChartSpec(
                    "scatter",
                    f"{b} vs {a}",
                    f"The most correlated pair (|r| = {stacked.max():.2f}).",
                    x=a,
                    y=b,
                    color=cat[0] if cat and df[cat[0]].nunique() <= 8 else None,
                )
            )
    if cat and num:
        c = min(cat, key=lambda c: df[c].nunique())
        if df[c].nunique() <= 10:
            specs.append(
                ChartSpec(
                    "box",
                    f"{measure} by {c}",
                    "A measure across groups: a box plot compares spread, not just totals.",
                    x=c,
                    y=measure,
                )
            )
    return specs[:limit]


def build(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    k = spec.kind
    if k == "line":
        frame = pd.DataFrame({"d": coerce_datetime(df[spec.x]), "v": coerce_numeric(df[spec.y])}).dropna()
        freq = spec.params.get("freq") or _pick_freq(frame["d"])
        series = frame.set_index("d")["v"].resample(freq).sum().reset_index()
        fig = px.line(series, x="d", y="v", markers=True, labels={"d": pretty(spec.x), "v": pretty(spec.y)})
        fig.update_traces(line=dict(width=2.5))
    elif k == "bar":
        agg = spec.params.get("agg", "sum")
        data = df.assign(_v=coerce_numeric(df[spec.y])).groupby(spec.x, observed=True)["_v"].agg(agg)
        data = data.sort_values(ascending=False).head(spec.params.get("top", 20)).reset_index()
        fig = px.bar(
            data, x=spec.x, y="_v", labels={"_v": pretty(f"{agg}_{spec.y}"), spec.x: pretty(spec.x)}, text_auto=".3s"
        )
    elif k == "pie":
        data = df[spec.x].value_counts().reset_index()
        data.columns = [spec.x, "count"]
        fig = px.pie(data, names=spec.x, values="count", hole=0.45)
    elif k == "histogram":
        fig = px.histogram(df.assign(_v=coerce_numeric(df[spec.x])), x="_v", nbins=40, labels={"_v": spec.x})
        fig.update_traces(marker_line_width=0.5, marker_line_color="white")
    elif k == "heatmap":
        num = spec.params.get("columns") or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        corr = correlation_matrix(df, num)
        fig = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    elif k == "scatter":
        frame = df.assign(**{spec.x: coerce_numeric(df[spec.x]), spec.y: coerce_numeric(df[spec.y])})
        if len(frame) > 5000:
            frame = frame.sample(5000, random_state=0)
        fig = px.scatter(frame, x=spec.x, y=spec.y, color=spec.color, opacity=0.65)
    elif k == "box":
        fig = px.box(df.assign(_v=coerce_numeric(df[spec.y])), x=spec.x, y="_v", labels={"_v": spec.y})
    else:
        raise ValueError(f"Unknown chart kind: {k}")
    return _style(fig, spec.title)


def figure_for_result(result: pd.DataFrame, title: str) -> go.Figure | None:
    """Pick a simple chart for a query result table (used by the chat)."""
    if result is None or result.empty or result.shape[1] < 2 or len(result) < 2:
        return None
    x, y = result.columns[0], result.columns[-1]
    if not pd.api.types.is_numeric_dtype(result[y]):
        return None
    labels = {x: pretty(x), y: pretty(y)}
    if pd.api.types.is_datetime64_any_dtype(result[x]) or "period" in str(x).lower() or "month" in str(x).lower():
        fig = px.line(result, x=x, y=y, markers=True, labels=labels)
    elif len(result) <= 40:
        fig = px.bar(result, x=x, y=y, text_auto=".3s", labels=labels)
    else:
        return None
    return _style(fig, title)
