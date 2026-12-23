"""Streamlit interface for the AI Data Analyst Agent.

Run:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from analyst.charts import ChartSpec, build, recommend_charts
from analyst.cleaning import CleaningOptions, clean_dataframe
from analyst.eda import (
    correlation_matrix,
    detect_anomalies,
    detect_trend,
    generate_insights,
    iqr_outliers,
    outlier_summary,
    strong_correlations,
)
from analyst.loader import DataLoadError, excel_sheet_names, load_bytes
from analyst.nlq import DataAnalystAgent
from analyst.profiling import CATEGORICAL, DATETIME, NUMERIC, profile_dataset
from analyst.report import build_html_report, build_markdown_summary

DATA_DIR = Path(__file__).parent / "data"
SAMPLES = {
    "Retail sales (synthetic, messy on purpose)": "retail_sales_sample.csv",
    "Iris flowers (real, Fisher 1936)": "iris.csv",
    "Employees (synthetic, Excel)": "employees_sample.xlsx",
    "Orders (synthetic, JSON)": "orders_sample.json",
}

st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")
st.markdown(
    """
<style>
.block-container{padding-top:1.6rem}
.kpi{background:linear-gradient(135deg,#eff6ff,#f8fafc);border:1px solid #dbeafe;border-radius:14px;padding:14px 18px}
.kpi .v{font-size:1.55rem;font-weight:700;color:#1d4ed8;line-height:1.2}
.kpi .l{font-size:.85rem;color:#475569}
.insight{border-left:4px solid #2563eb;background:#f8fafc;padding:8px 12px;border-radius:6px;margin:6px 0}
.tag{display:inline-block;background:#e0e7ff;color:#3730a3;border-radius:6px;padding:0 7px;font-size:.75rem;margin-right:6px}
</style>""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------ cached steps
@st.cache_data(show_spinner="Reading file...")
def _load(raw: bytes, name: str, sheet: str | None):
    ds = load_bytes(raw, name, sheet=sheet if sheet else 0)
    return ds.df, ds.name, ds.file_format, ds.encoding


@st.cache_data(show_spinner="Profiling...")
def _profile(df: pd.DataFrame):
    return profile_dataset(df)


@st.cache_data(show_spinner="Cleaning...")
def _clean(df: pd.DataFrame, opts: dict):
    cleaned, log = clean_dataframe(df, CleaningOptions(**opts))
    return cleaned, log


@st.cache_resource(show_spinner=False)
def _agent(key: str, _df: pd.DataFrame, _profile):
    return DataAnalystAgent(_df, _profile)


def kpi(col, label: str, value) -> None:
    col.markdown(
        f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div></div>", unsafe_allow_html=True
    )


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📊 AI Data Analyst")
    st.caption("Upload a dataset and ask questions in plain English. Everything runs locally, no paid API.")
    source = st.radio("Data source", ["Sample dataset", "Upload a file"], horizontal=True)
    raw, filename = None, None
    if source == "Upload a file":
        up = st.file_uploader("CSV, Excel or JSON", type=["csv", "tsv", "txt", "xlsx", "xls", "json"])
        if up is not None:
            raw, filename = up.getvalue(), up.name
    else:
        choice = st.selectbox("Sample", list(SAMPLES), key="sample")
        path = DATA_DIR / SAMPLES[choice]
        raw, filename = path.read_bytes(), path.name

    sheet = None
    if raw and filename and filename.lower().endswith((".xlsx", ".xls")):
        sheets = excel_sheet_names(raw)
        if len(sheets) > 1:
            sheet = st.selectbox("Sheet", sheets)

    st.divider()
    st.subheader("Cleaning")
    use_clean = st.toggle(
        "Analyse the cleaned data",
        value=True,
        help="Every step is listed in the Data quality tab, so nothing is changed silently.",
    )
    with st.expander("Cleaning options"):
        opts = dict(
            standardize_column_names=st.checkbox("snake_case column names", True),
            trim_whitespace=st.checkbox("Trim whitespace", True),
            normalize_null_tokens=st.checkbox("Treat 'N/A', '-', 'null' as missing", True),
            fix_types=st.checkbox("Fix number/date types stored as text", True),
            unify_category_case=st.checkbox("Merge label variants ('cairo' = 'Cairo')", True),
            drop_duplicates=st.checkbox("Remove duplicate rows", True),
            numeric_fill=st.selectbox("Fill missing numbers with", ["median", "mean", "zero", "none"]),
            categorical_fill=st.selectbox("Fill missing labels with", ["unknown", "mode", "none"]),
        )

if not raw:
    st.title("AI Data Analyst Agent")
    st.info("👈 Upload a CSV, Excel or JSON file, or pick a sample dataset to begin.")
    st.stop()

try:
    df_raw, ds_name, ds_format, ds_encoding = _load(raw, filename, sheet)
except DataLoadError as exc:
    st.error(f"Could not load **{filename}**: {exc}")
    st.stop()

key = hashlib.md5(raw).hexdigest() + str(sheet) + str(sorted(opts.items())) + str(use_clean)
raw_profile = _profile(df_raw)
if use_clean:
    df, clean_log = _clean(df_raw, opts)
else:
    df, clean_log = df_raw, None
profile = _profile(df) if use_clean else raw_profile
agent = _agent(key, df, profile)

st.title(f"{ds_name}")
st.caption(
    f"{ds_format.upper()} file · {len(df_raw):,} rows × {df_raw.shape[1]} columns loaded"
    + (f" · encoding {ds_encoding}" if ds_encoding else "")
    + (" · showing cleaned data" if use_clean else " · showing raw data")
)

tabs = st.tabs(
    ["📋 Overview", "🧹 Data quality", "📊 Explore", "📈 Trends & anomalies", "💬 Ask your data", "📄 Report & export"]
)

# ------------------------------------------------------------------ overview
with tabs[0]:
    c = st.columns(5)
    kpi(c[0], "Rows", f"{profile.rows:,}")
    kpi(c[1], "Columns", profile.columns)
    kpi(c[2], "Missing cells", f"{profile.total_missing:,}")
    kpi(c[3], "Duplicate rows", f"{profile.duplicate_rows:,}")
    kpi(c[4], "Quality score", f"{profile.quality['score']:.0f} · {profile.quality['grade']}")
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Key insights")
        for ins in generate_insights(df, profile):
            st.markdown(
                f"<div class='insight'><span class='tag'>{ins['category']}</span>{ins['text']}</div>",
                unsafe_allow_html=True,
            )
    with right:
        st.subheader("Column types")
        counts = profile.summary_table()["type"].value_counts().reset_index()
        counts.columns = ["type", "columns"]
        fig = px.pie(counts, names="type", values="columns", hole=0.5)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=260, legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Columns")
    st.dataframe(profile.summary_table(), use_container_width=True, hide_index=True)
    st.subheader("Preview")
    st.dataframe(df.head(200), use_container_width=True)

# ------------------------------------------------------------- data quality
with tabs[1]:
    rq, cq = raw_profile.quality, profile.quality
    c = st.columns(4)
    for i, part in enumerate(["completeness", "uniqueness", "validity", "consistency"]):
        delta = cq["parts"][part] - rq["parts"][part] if use_clean else None
        c[i].metric(part.capitalize(), f"{cq['parts'][part]}/25", delta=f"{delta:+.1f}" if delta else None)
    st.caption(
        "Quality score = completeness (non-missing cells) + uniqueness (no duplicate rows) + "
        "validity (text values that parse as the right type) + consistency (no label variants), 25 points each."
    )
    a, b = st.columns(2)
    with a:
        st.subheader("Missing values (raw data)")
        miss = raw_profile.summary_table()[["column", "missing", "missing_%"]]
        miss = miss[miss["missing"] > 0].sort_values("missing", ascending=False)
        if miss.empty:
            st.success("No missing values.")
        else:
            st.plotly_chart(
                px.bar(miss, x="column", y="missing_%", text="missing").update_layout(height=320),
                use_container_width=True,
            )
    with b:
        st.subheader("Cleaning log")
        if clean_log is None:
            st.info("Cleaning is turned off in the sidebar.")
        elif not clean_log.steps:
            st.success("Nothing needed cleaning.")
        else:
            st.dataframe(clean_log.to_frame(), use_container_width=True, hide_index=True)
    st.subheader("Outliers (IQR rule)")
    num_cols = profile.columns_of(NUMERIC)
    if num_cols:
        st.dataframe(outlier_summary(df, num_cols), use_container_width=True, hide_index=True)
    if raw_profile.duplicate_rows:
        with st.expander(f"Show the {raw_profile.duplicate_rows} duplicate rows in the raw data"):
            st.dataframe(
                df_raw[df_raw.duplicated(keep=False)].sort_values(list(df_raw.columns[:2])), use_container_width=True
            )

# ------------------------------------------------------------------ explore
with tabs[2]:
    st.subheader("Recommended charts")
    specs = recommend_charts(df, profile)
    if not specs:
        st.info("No charts to recommend for this dataset.")
    cols = st.columns(2)
    for i, spec in enumerate(specs):
        with cols[i % 2]:
            try:
                st.plotly_chart(build(df, spec), use_container_width=True, key=f"rec{i}")
                st.caption(f"Why: {spec.reason}")
            except Exception as exc:
                st.warning(f"Could not draw '{spec.title}': {exc}")
    st.divider()
    st.subheader("Build your own chart")
    kinds = {
        "Bar (sum by group)": "bar",
        "Line over time": "line",
        "Histogram": "histogram",
        "Scatter": "scatter",
        "Box": "box",
        "Donut": "pie",
    }
    k = st.selectbox("Chart type", list(kinds))
    kind = kinds[k]
    all_cols = list(df.columns)
    num = profile.columns_of(NUMERIC)
    cats = profile.columns_of(CATEGORICAL)
    dts = profile.columns_of(DATETIME)
    try:
        if kind == "bar" and cats and num:
            x = st.selectbox("Group by", cats)
            y = st.selectbox("Measure", num)
            agg = st.selectbox("Aggregation", ["sum", "mean", "median", "count", "max", "min"])
            spec = ChartSpec("bar", f"{agg} of {y} by {x}", "", x=x, y=y, params={"agg": agg})
        elif kind == "line" and dts and num:
            x = st.selectbox("Date", dts)
            y = st.selectbox("Measure", num)
            freq = st.selectbox(
                "Period",
                {"D": "Day", "W": "Week", "ME": "Month", "QE": "Quarter"}.keys(),
                index=2,
                format_func=lambda f: {"D": "Day", "W": "Week", "ME": "Month", "QE": "Quarter"}[f],
            )
            spec = ChartSpec("line", f"{y} per period", "", x=x, y=y, params={"freq": freq})
        elif kind == "histogram" and num:
            spec = ChartSpec("histogram", "Distribution", "", x=st.selectbox("Column", num))
        elif kind == "scatter" and len(num) >= 2:
            x = st.selectbox("X", num)
            y = st.selectbox("Y", [c for c in num if c != x])
            color = st.selectbox("Colour by", ["(none)"] + [c for c in cats if df[c].nunique() <= 12])
            spec = ChartSpec("scatter", f"{y} vs {x}", "", x=x, y=y, color=None if color == "(none)" else color)
        elif kind == "box" and cats and num:
            x = st.selectbox("Group", [c for c in cats if df[c].nunique() <= 20] or cats)
            y = st.selectbox("Measure", num)
            spec = ChartSpec("box", f"{y} by {x}", "", x=x, y=y)
        elif kind == "pie" and cats:
            spec = ChartSpec("pie", "Share of rows", "", x=st.selectbox("Column", cats))
        else:
            spec = None
            st.info("This dataset doesn't have the column types this chart needs.")
        if spec:
            st.plotly_chart(build(df, spec), use_container_width=True, key="custom")
    except Exception as exc:
        st.error(f"Could not draw the chart: {exc}")

    if len(num) >= 2:
        st.subheader("Correlations")
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        corr = correlation_matrix(df, num, method)
        st.plotly_chart(
            px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
            use_container_width=True,
        )
        strong = strong_correlations(corr, 0.5)
        if not strong.empty:
            st.dataframe(strong, use_container_width=True, hide_index=True)

# --------------------------------------------------------- trends/anomalies
with tabs[3]:
    num = profile.numeric_by_importance()
    dts = profile.columns_of(DATETIME)
    st.subheader("Trend detection")
    if dts and num:
        a, b = st.columns(2)
        dcol = a.selectbox("Date column", dts)
        vcol = b.selectbox("Measure", num, key="trend_measure")
        tr = detect_trend(df, dcol, vcol)
        if tr is None:
            st.info("Not enough dated rows to test for a trend.")
        else:
            word = {"D": "day", "W": "week", "ME": "month", "QE": "quarter"}[tr.freq]
            c = st.columns(3)
            c[0].metric("Direction", tr.direction)
            c[1].metric(f"Change per {word}", f"{tr.slope_per_period:,.2f}")
            c[2].metric("p-value", f"{tr.p_value:.3f}")
            frame = tr.series.reset_index()
            frame.columns = ["period", vcol]
            fig = px.line(frame, x="period", y=vcol, markers=True)
            fig.add_scatter(
                x=frame["period"],
                y=pd.Series(range(len(frame))) * tr.slope_per_period
                + (frame[vcol].mean() - tr.slope_per_period * (len(frame) - 1) / 2),
                mode="lines",
                name="linear trend",
                line=dict(dash="dash"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "The trend is a least-squares line over the period totals. p < 0.05 means the slope is unlikely to be chance."
            )
    else:
        st.info("Trend detection needs a date column and a numeric column.")

    st.subheader("Anomaly detection (Isolation Forest)")
    if num:
        chosen = st.multiselect("Columns to use", num, default=num[: min(4, len(num))])
        contamination = st.slider("Expected share of anomalies", 0.005, 0.10, 0.02, 0.005)
        if chosen:
            anomalies = detect_anomalies(df, chosen, contamination=contamination)
            if anomalies.empty:
                st.info("Need at least 30 complete rows to look for anomalies.")
            else:
                st.write(f"**{len(anomalies)}** rows look unusual when these columns are combined:")
                st.dataframe(anomalies.head(100), use_container_width=True)
        col = st.selectbox("Outliers in one column (IQR rule)", num)
        mask = iqr_outliers(df[col])
        fig = px.box(df, y=col, points="outliers")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"{int(mask.sum())} values outside 1.5 × IQR.")

# ------------------------------------------------------------- ask your data
with tabs[4]:
    st.subheader("Ask a question about the data")
    st.caption(
        "Your question is turned into SQL and run on the data with DuckDB. The SQL is shown under each answer. "
        "You can also type your own SELECT query against the table `data`."
    )
    history_key = f"chat_{key}"
    st.session_state.setdefault(history_key, [])
    ex = agent.example_questions()
    st.write("Try:")
    ex_cols = st.columns(min(4, len(ex)) or 1)
    clicked = None
    for i, e in enumerate(ex[:8]):
        if ex_cols[i % len(ex_cols)].button(e, key=f"ex{i}", use_container_width=True):
            clicked = e
    for turn in st.session_state[history_key]:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            res = turn["r"]
            st.markdown(res.answer)
            if res.figure is not None:
                st.plotly_chart(res.figure, use_container_width=True, key=f"fig{id(res)}")
            if res.table is not None:
                st.dataframe(res.table, use_container_width=True, hide_index=True)
            if res.sql:
                with st.expander("SQL"):
                    st.code(res.sql, language="sql")
    question = st.chat_input("e.g. Top 5 products by revenue in 2024") or clicked
    if question:
        st.session_state[history_key].append({"q": question, "r": agent.ask(question)})
        st.rerun()

# ---------------------------------------------------------- report & export
with tabs[5]:
    st.subheader("Downloads")
    insights = generate_insights(df, profile)
    a, b, c = st.columns(3)
    a.download_button(
        "⬇️ Cleaned data (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ds_name}_cleaned.csv",
        mime="text/csv",
        use_container_width=True,
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="data")
        profile.summary_table().to_excel(xw, index=False, sheet_name="columns")
        if clean_log is not None:
            clean_log.to_frame().to_excel(xw, index=False, sheet_name="cleaning_log")
    b.download_button(
        "⬇️ Cleaned data + profile (Excel)",
        buf.getvalue(),
        file_name=f"{ds_name}_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    c.download_button(
        "⬇️ Summary (Markdown)",
        build_markdown_summary(profile, insights, ds_name),
        file_name=f"{ds_name}_summary.md",
        use_container_width=True,
    )
    st.write("")
    if st.button("Build the full HTML report", type="primary"):
        with st.spinner("Building report..."):
            html_report = build_html_report(df, profile, ds_name, clean_log)
        st.download_button("⬇️ Download HTML report", html_report, file_name=f"{ds_name}_report.html", mime="text/html")
        st.success("Report ready. It opens in any browser; charts are interactive.")
