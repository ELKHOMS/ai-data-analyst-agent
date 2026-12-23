# AI Data Analyst Agent

Upload a CSV, Excel or JSON file and get an analyst's first pass in seconds: data types, data quality score, a transparent cleaning pipeline, automatic charts, trends, anomalies and plain-English insights. Then **ask questions in plain English** ("Top 5 products by revenue in 2024") and get an answer, a chart and the exact SQL that produced it.

**Live demo:** https://elkhoms-ai-data-analyst.streamlit.app (upload your own file or try the built-in sample datasets; if the app is asleep, click the wake-up button and wait about a minute)

Everything runs locally. There is **no paid AI API**: questions are understood by a rule-based parser and answered by real SQL queries (DuckDB) on your data, so every number can be checked.

![tests](https://github.com/ELKHOMS/ai-data-analyst-agent/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

---

## Features

| Area | What it does |
|---|---|
| **Loading** | CSV / TSV (auto-detects `,` `;` `\|` and tab, UTF-8 / Arabic cp1256 / Latin-1), Excel with sheet picker, JSON (records, wrapped records, JSON Lines, nested objects flattened) |
| **Profiling** | Semantic column types (numeric, categorical, datetime, boolean, identifier, text), missing values, unique counts, statistics, skew |
| **Data quality score** | 0-100 from four checks, 25 points each: completeness, uniqueness, validity, consistency |
| **Cleaning** | snake_case names, trim spaces, `N/A`/`-`/`null` → missing, numbers and dates stored as text fixed, label variants merged (`cairo` / `CAIRO` / `Cairo `), duplicates removed, missing values filled. **Every step is logged** and the original data is never modified. |
| **EDA** | Recommended charts (with the reason for each), custom chart builder, Pearson/Spearman correlation heatmap, strong-correlation table |
| **Trends** | Period totals with a least-squares trend line and p-value, so "upward" only means upward when it is statistically clear |
| **Outliers & anomalies** | IQR rule per column, z-score, and multivariate anomalies with Isolation Forest |
| **Insights** | Plain-language findings generated only from computed values (top segments and their share, skew, correlations, trends, outliers, quality) |
| **Ask your data** | Natural-language questions → query plan → DuckDB SQL → answer + chart + SQL. You can also type your own `SELECT`. |
| **Export** | Cleaned CSV, Excel workbook (data + column profile + cleaning log), Markdown summary, full interactive HTML report |
| **CLI** | `python -m analyst file.csv --ask "..." --out report.html` |

## Screenshots

Charts below were produced by the app's own code from the sample retail dataset (`python scripts/make_readme_images.py`).

| Revenue over time | Total revenue by region |
|---|---|
| ![trend](docs/images/trend.png) | ![bar](docs/images/bar_by_group.png) |

| Answer to "Top 5 products by revenue" | Correlation heatmap |
|---|---|
| ![chat](docs/images/chat_answer_chart.png) | ![corr](docs/images/correlation.png) |

<!-- App screenshots: run the app and save these three images to docs/screenshots/, then uncomment.
![Overview tab](docs/screenshots/overview.png)
![Ask your data tab](docs/screenshots/ask.png)
![Data quality tab](docs/screenshots/quality.png)
-->

A sample of the generated HTML report is in [`docs/sample_report.html`](docs/sample_report.html) (download and open it in a browser).

## Example questions

On the sample retail data (after cleaning):

| Question | SQL the agent generates | Answer |
|---|---|---|
| Which region has the highest sales? | `SELECT "region", SUM("revenue") AS sum_revenue FROM data GROUP BY "region" ORDER BY sum_revenue DESC LIMIT 1` | Cairo, 12,026,932.25 |
| Top 5 products by revenue | `... GROUP BY "product" ORDER BY sum_revenue DESC LIMIT 5` | Laptop, Smartphone, Vacuum Cleaner, Smartwatch, Air Fryer |
| average revenue by category in 2024 | `... WHERE year("order_date") = 2024 GROUP BY "category" ...` | Electronics highest (19,467), Beauty lowest (2,982) |
| number of orders where quantity > 5 | `SELECT COUNT(*) AS row_count FROM data WHERE "quantity" > 5` | 52 |

| Monthly revenue | `SELECT date_trunc('month', "order_date") AS period, SUM("revenue") ...` | 24 monthly totals + line chart |
| Share of revenue by category | window function `SUM(...) OVER ()` for percentages | Electronics 72.49% |
| Correlation between quantity and revenue | `SELECT corr("quantity", "revenue") ...` | r = 0.583, moderate positive |

What the parser understands:

- **Aggregations:** average/mean, total/sum, max/highest, min/lowest, median, standard deviation, count / how many, distinct/unique
- **Grouping:** "by region", "per category", "for each product", "monthly", "per year", "over time"
- **Ranking:** "top 5", "bottom 3", "which ... has the highest/lowest ..."
- **Filters:** category values mentioned anywhere ("in Cairo", "for Electronics", "not Online"), numeric comparisons ("price > 100", "quantity at least 3"), years ("in 2024"), true/false columns ("how many employees are remote")
- **Other:** share/percentage, correlation, describe/distribution, list categories, missing values, list columns
- **Column names** are matched by exact name, plural, partial name ("petal length" → `petal_length_cm`), synonyms ("sales" → `revenue`) and fuzzy matching
- **Sensible defaults:** money and counts are summed, scores, prices, ages and measurements are averaged

If a question isn't understood, the agent says so and suggests questions that work for the loaded dataset. It never guesses silently: when it has to pick a column you didn't name, the answer says which one.

## Architecture

```mermaid
flowchart LR
    U[User] -->|upload / question| UI[Streamlit app<br/>app.py]
    U -->|terminal| CLI[CLI<br/>python -m analyst]
    UI --> L[loader.py<br/>CSV · Excel · JSON]
    CLI --> L
    L --> P[profiling.py<br/>types · stats · quality score]
    P --> C[cleaning.py<br/>logged pipeline]
    C --> E[eda.py<br/>outliers · anomalies<br/>correlation · trends · insights]
    C --> CH[charts.py<br/>recommendations · Plotly]
    C --> N[nlq.py<br/>question → plan → SQL]
    N --> D[(DuckDB<br/>in-memory, read-only)]
    D --> N
    E --> R[report.py<br/>HTML · Markdown]
    CH --> R
    N --> UI
    R --> UI
```

```
ai-data-analyst-agent/
├── app.py                  # Streamlit UI (6 tabs)
├── analyst/
│   ├── loader.py           # file reading, encoding/delimiter detection, validation
│   ├── profiling.py        # semantic types, column stats, data quality score
│   ├── cleaning.py         # cleaning pipeline + CleaningLog
│   ├── eda.py              # outliers, Isolation Forest, correlations, trends, insights
│   ├── charts.py           # chart recommendation + Plotly builders
│   ├── nlq.py              # natural-language → SQL agent
│   ├── report.py           # HTML / Markdown reports
│   └── __main__.py         # command-line interface
├── data/                   # sample datasets (see below)
├── scripts/                # sample-data generator, README image renderer
├── tests/                  # 52 unit + integration tests
└── docs/                   # images and a sample report
```

### How "Ask your data" works

1. **Parse.** `QuestionParser` normalises the question, finds the columns it mentions (`ColumnMatcher`), and detects the aggregation, grouping, time grain, ranking and filters. Categorical filter values are matched against the actual values in the data.
2. **Plan.** The result is a `QueryPlan` (intent, measure, aggregation, group-by, filters, limit, order).
3. **SQL.** `plan_to_sql` writes the SQL. Column names are quoted and literals escaped, so user text never becomes raw SQL.
4. **Run.** DuckDB runs the query on an in-memory copy of the DataFrame with external file access disabled; only a single `SELECT`/`WITH` statement is accepted.
5. **Answer.** `write_answer` builds the sentence from the result rows, and a chart is picked for the result shape.

This design keeps answers **verifiable**: the SQL is always shown, and the tests check every answer type against the same calculation done in pandas.

## Installation

Requires Python 3.10+. Tested on Python 3.13 with pandas 2.2 and 3.0.

```bash
git clone https://github.com/ELKHOMS/ai-data-analyst-agent.git
cd ai-data-analyst-agent
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Pick a sample dataset in the sidebar or upload your own file.

Command line, without the web app:

```bash
python -m analyst data/retail_sales_sample.csv \
    --ask "Which region has the highest revenue?" \
    --ask "Monthly revenue" \
    --out report.html --clean-csv cleaned.csv
```

## Datasets

| File | Source | Notes |
|---|---|---|
| `data/retail_sales_sample.csv` | **Synthetic**, generated by `scripts/make_sample_data.py` (fixed seed) | 3,025 orders for an imaginary Egyptian retailer, 2023-2024. Problems were added on purpose so the cleaning has work to do: 120 missing values, 25 duplicate rows, region labels in mixed case with extra spaces, prices stored as text (`"1,234.00"`), 8 data-entry outliers (quantity × 40), `N/A` placeholders. **Not real business data.** |
| `data/iris.csv` | **Real**: Fisher's Iris data (1936), from the copy bundled with scikit-learn | 150 flowers, 4 measurements, 3 species. It contains one genuine duplicate row, which the cleaner removes. |
| `data/employees_sample.xlsx` | **Synthetic** | 150 employees; shows Excel loading and true/false columns |
| `data/orders_sample.json` | **Synthetic** | 200 orders as JSON records |

Regenerate the synthetic files with `python scripts/make_sample_data.py`.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

52 tests:

- **Unit tests** for loading (encodings, delimiters, Excel, JSON shapes, error messages), type inference, the quality score, every cleaning step, outliers, anomalies, trend detection, correlations, chart building and reports.
- **Answer-correctness tests**: each question type is answered by the agent and compared with the same calculation in pandas (totals by group, top-N, filters, year filters, counts, distinct counts, shares, correlations), on two datasets.
- **Safety tests**: multiple statements and file-reading SQL (`read_csv('/etc/passwd')`) are rejected.
- **Integration tests**: the real Streamlit app is run headlessly with `streamlit.testing.v1.AppTest`, each sample dataset is loaded, and a chat question is asked end to end.

GitHub Actions runs the tests on every push (`.github/workflows/tests.yml`).

## Limitations

- The question parser is rule-based. It covers the common analytical questions listed above, but not free-form questions like "why did sales drop in March?". Unsupported questions get a clear message, not a made-up answer.
- English questions only for now.
- Trend detection uses a straight-line fit on period totals; it does not model seasonality.
- Very large files (over ~2 million rows) are rejected to keep the app responsive.

## Future improvements

- Optional LLM mode (local model through Ollama, or an API key) that writes SQL for questions the rules can't parse, still showing the SQL
- Arabic questions
- Seasonal decomposition and simple forecasting
- Joins across several uploaded files
- Saved analysis sessions

## License

MIT. See [LICENSE](LICENSE).
