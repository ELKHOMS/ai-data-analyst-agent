import pandas as pd
import plotly.graph_objects as go

from analyst.charts import build, recommend_charts
from analyst.eda import (
    correlation_matrix,
    detect_anomalies,
    detect_trend,
    generate_insights,
    iqr_outliers,
    strong_correlations,
)
from analyst.profiling import profile_dataset
from analyst.report import build_html_report, build_markdown_summary


def test_iqr_outliers_catches_injected_values(retail_clean):
    mask = iqr_outliers(retail_clean["quantity"])
    assert mask.sum() >= 8
    assert retail_clean.loc[mask, "quantity"].min() > retail_clean["quantity"].median()


def test_anomalies_returned_sorted(retail_clean):
    out = detect_anomalies(retail_clean, ["quantity", "revenue", "unit_price"], contamination=0.01)
    assert 0 < len(out) <= 40
    assert out["anomaly_score"].is_monotonic_decreasing


def test_trend_on_known_series():
    dates = pd.date_range("2023-01-01", periods=365, freq="D")
    df = pd.DataFrame({"d": dates, "v": range(365)})
    tr = detect_trend(df, "d", "v")
    assert tr.direction == "upward" and tr.p_value < 0.05


def test_strong_correlations():
    df = pd.DataFrame({"a": range(100), "b": [2 * x + 1 for x in range(100)], "c": [x % 7 for x in range(100)]})
    s = strong_correlations(correlation_matrix(df, ["a", "b", "c"]), 0.5)
    assert len(s) == 1 and s.iloc[0]["r"] == 1.0


def test_insights_use_real_numbers(retail_clean):
    p = profile_dataset(retail_clean)
    texts = " ".join(i["text"] for i in generate_insights(retail_clean, p))
    top_region = retail_clean.groupby("region")["revenue"].sum().idxmax()
    assert f"'{top_region}' leads 'revenue'" in texts


def test_every_recommended_chart_builds(retail_clean):
    p = profile_dataset(retail_clean)
    specs = recommend_charts(retail_clean, p)
    assert {"line", "bar", "histogram"} <= {s.kind for s in specs}
    for s in specs:
        assert isinstance(build(retail_clean, s), go.Figure)


def test_html_and_markdown_report(retail_clean):
    p = profile_dataset(retail_clean)
    html = build_html_report(retail_clean, p, "retail")
    assert html.startswith("<!DOCTYPE html>") and "Key insights" in html and "plotly" in html
    md = build_markdown_summary(p, generate_insights(retail_clean, p), "retail")
    assert md.startswith("# Analysis summary: retail")


def test_cli_writes_report(tmp_path, capsys):
    from conftest import DATA

    from analyst.__main__ import main

    out = tmp_path / "r.html"
    assert main([str(DATA / "iris.csv"), "--out", str(out), "--ask", "average petal length by species"]) == 0
    assert out.read_text().startswith("<!DOCTYPE html>")
    assert "virginica" in capsys.readouterr().out
    assert main([str(tmp_path / "missing.csv")]) == 2
