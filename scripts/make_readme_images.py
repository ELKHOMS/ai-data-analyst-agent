"""Render the charts in docs/images from the sample data with the app's own
chart code. Needs the dev extra `kaleido==0.2.1` (see requirements-dev.txt).

Run:  python scripts/make_readme_images.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import plotly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaleido.scopes.plotly import PlotlyScope  # noqa: E402

from analyst import DataAnalystAgent, clean_dataframe, load_path, profile_dataset  # noqa: E402
from analyst.charts import build, recommend_charts  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
scope = PlotlyScope(plotlyjs=os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js"))


def save(fig, name: str, w: int = 900, h: int = 450) -> None:
    (OUT / name).write_bytes(scope.transform(fig.to_plotly_json(), format="png", width=w, height=h, scale=2))
    print("wrote", name)


df, log = clean_dataframe(load_path(ROOT / "data" / "retail_sales_sample.csv").df)
profile = profile_dataset(df)
specs = {s.kind: s for s in recommend_charts(df, profile)}
save(build(df, specs["line"]), "trend.png")
save(build(df, specs["bar"]), "bar_by_group.png")
save(build(df, specs["heatmap"]), "correlation.png", 700, 520)

agent = DataAnalystAgent(df, profile)
res = agent.ask("Top 5 products by revenue")
save(res.figure, "chat_answer_chart.png")
print(res.answer)
print(res.sql)
