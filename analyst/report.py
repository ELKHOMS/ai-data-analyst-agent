"""Build a standalone HTML analysis report (and a Markdown summary)."""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

from .charts import build, recommend_charts
from .cleaning import CleaningLog
from .eda import correlation_matrix, generate_insights, outlier_summary, strong_correlations
from .profiling import NUMERIC, DatasetProfile

_CSS = """
body{font-family:Inter,Segoe UI,Arial,sans-serif;margin:0;background:#f8fafc;color:#0f172a}
header{background:linear-gradient(120deg,#1e3a8a,#2563eb);color:#fff;padding:32px 48px}
header h1{margin:0 0 6px;font-size:28px} header p{margin:0;opacity:.85}
main{max-width:1100px;margin:0 auto;padding:24px 48px 64px}
section{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:20px 24px;margin:18px 0}
h2{font-size:19px;margin-top:0;color:#1e3a8a}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}
.kpi{background:#eff6ff;border-radius:10px;padding:14px}
.kpi b{display:block;font-size:22px;color:#1d4ed8} .kpi span{font-size:13px;color:#475569}
table{border-collapse:collapse;width:100%;font-size:13px} th,td{border-bottom:1px solid #e2e8f0;padding:6px 8px;text-align:left}
th{background:#f1f5f9} li{margin:6px 0} .tag{display:inline-block;background:#e0e7ff;color:#3730a3;border-radius:6px;padding:1px 7px;font-size:12px;margin-right:6px}
footer{color:#64748b;font-size:12px;text-align:center;margin-top:24px}
"""


def _table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p><i>Nothing to show.</i></p>"
    return df.head(max_rows).to_html(index=False, border=0, float_format=lambda x: f"{x:,.3f}", na_rep="")


def build_html_report(
    df: pd.DataFrame,
    profile: DatasetProfile,
    dataset_name: str,
    cleaning_log: CleaningLog | None = None,
    include_charts: bool = True,
) -> str:
    q = profile.quality
    insights = generate_insights(df, profile)
    num = profile.columns_of(NUMERIC)
    corr = strong_correlations(correlation_matrix(df, num), 0.5)
    outliers = outlier_summary(df, num)

    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Analysis report - {html.escape(dataset_name)}</title><style>{_CSS}</style>",
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script></head><body>",
        f"<header><h1>Analysis report: {html.escape(dataset_name)}</h1>",
        f"<p>Generated {datetime.now():%Y-%m-%d %H:%M} by AI Data Analyst Agent. "
        "All figures are computed from the uploaded data.</p></header><main>",
    ]

    parts.append("<section><h2>Overview</h2><div class='kpis'>")
    for label, value in [
        ("Rows", f"{profile.rows:,}"),
        ("Columns", profile.columns),
        ("Missing cells", f"{profile.total_missing:,} ({profile.missing_pct:.1f}%)"),
        ("Duplicate rows", f"{profile.duplicate_rows:,}"),
        ("Quality score", f"{q['score']} / 100 ({q['grade']})"),
    ]:
        parts.append(f"<div class='kpi'><b>{value}</b><span>{label}</span></div>")
    parts.append("</div></section>")

    parts.append("<section><h2>Key insights</h2><ul>")
    for ins in insights:
        parts.append(f"<li><span class='tag'>{html.escape(ins['category'])}</span>{html.escape(ins['text'])}</li>")
    parts.append("</ul></section>")

    parts.append("<section><h2>Columns</h2>" + _table(profile.summary_table(), 200) + "</section>")

    qp = q["parts"]
    parts.append(
        "<section><h2>Data quality</h2><p>" + " · ".join(f"{k.capitalize()}: {v}/25" for k, v in qp.items()) + "</p>"
    )
    if q["inconsistent_columns"]:
        parts.append(
            "<p>Columns with inconsistent labels: " + html.escape(", ".join(q["inconsistent_columns"])) + "</p>"
        )
    parts.append("</section>")

    if cleaning_log is not None and cleaning_log.steps:
        parts.append("<section><h2>Cleaning steps applied</h2>" + _table(cleaning_log.to_frame(), 100) + "</section>")

    if num:
        stats = (
            df[num].apply(pd.to_numeric, errors="coerce").describe().T.reset_index().rename(columns={"index": "column"})
        )
        parts.append("<section><h2>Numeric summary</h2>" + _table(stats, 100) + "</section>")
    parts.append("<section><h2>Strong correlations (|r| ≥ 0.5)</h2>" + _table(corr) + "</section>")
    parts.append("<section><h2>Outliers (IQR rule)</h2>" + _table(outliers) + "</section>")

    if include_charts:
        parts.append("<section><h2>Charts</h2>")
        for i, spec in enumerate(recommend_charts(df, profile)):
            try:
                fig = build(df, spec)
            except Exception:
                continue
            parts.append(f"<p><b>{html.escape(spec.title)}</b> - {html.escape(spec.reason)}</p>")
            parts.append(fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"chart{i}"))
        parts.append("</section>")

    parts.append(
        "<footer>AI Data Analyst Agent · open-source · no data leaves your machine</footer></main></body></html>"
    )
    return "".join(parts)


def build_markdown_summary(profile: DatasetProfile, insights: list[dict], dataset_name: str) -> str:
    lines = [
        f"# Analysis summary: {dataset_name}",
        "",
        f"- Rows: {profile.rows:,}",
        f"- Columns: {profile.columns}",
        f"- Missing cells: {profile.total_missing:,} ({profile.missing_pct:.1f}%)",
        f"- Duplicate rows: {profile.duplicate_rows:,}",
        f"- Quality score: {profile.quality['score']}/100 ({profile.quality['grade']})",
        "",
        "## Insights",
        "",
    ]
    lines += [f"- **{i['category']}:** {i['text']}" for i in insights]
    return "\n".join(lines) + "\n"
