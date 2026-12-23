import pytest


def _sum(df, col, by):
    return df.groupby(by)[col].sum()


def test_row_count(agent, retail_clean):
    r = agent.ask("How many rows are there?")
    assert r.table.iloc[0, 0] == len(retail_clean)


def test_average(agent, retail_clean):
    r = agent.ask("What is the average revenue?")
    assert r.table.iloc[0, 0] == pytest.approx(retail_clean["revenue"].mean())
    assert 'AVG("revenue")' in r.sql


def test_group_total_matches_pandas(agent, retail_clean):
    r = agent.ask("Total revenue by region")
    expected = _sum(retail_clean, "revenue", "region").sort_values(ascending=False)
    assert list(r.table["region"]) == list(expected.index)
    assert r.table["sum_revenue"].tolist() == pytest.approx(expected.tolist())


def test_top_n(agent, retail_clean):
    r = agent.ask("Top 5 products by revenue")
    expected = _sum(retail_clean, "revenue", "product").nlargest(5)
    assert list(r.table["product"]) == list(expected.index)


def test_which_highest(agent, retail_clean):
    r = agent.ask("Which region has the highest sales?")  # 'sales' is a synonym of revenue
    assert len(r.table) == 1
    assert r.table.iloc[0, 0] == _sum(retail_clean, "revenue", "region").idxmax()


def test_bottom_by_average(agent, retail_clean):
    r = agent.ask("bottom 3 products by average rating")
    expected = retail_clean.groupby("product")["rating"].mean().nsmallest(3)
    assert list(r.table["product"]) == list(expected.index)


def test_monthly_trend(agent, retail_clean):
    r = agent.ask("Monthly revenue")
    assert r.plan.intent == "trend" and r.plan.time_grain == "month"
    assert len(r.table) == 24
    assert r.table.iloc[:, 1].sum() == pytest.approx(retail_clean["revenue"].sum())


def test_share(agent):
    r = agent.ask("Share of revenue by category")
    assert r.table["share_pct"].sum() == pytest.approx(100, abs=0.05)


def test_filters_category_and_region(agent, retail_clean):
    r = agent.ask("total revenue for Electronics in Cairo")
    m = (retail_clean["category"] == "Electronics") & (retail_clean["region"] == "Cairo")
    assert r.table.iloc[0, 0] == pytest.approx(retail_clean.loc[m, "revenue"].sum())


def test_year_filter(agent, retail_clean):
    r = agent.ask("average revenue by channel in 2024")
    sub = retail_clean[retail_clean["order_date"].dt.year == 2024]
    expected = sub.groupby("channel")["revenue"].mean()
    got = dict(zip(r.table["channel"], r.table["avg_revenue"]))
    assert got == pytest.approx(expected.to_dict())


def test_numeric_filter_count(agent, retail_clean):
    r = agent.ask("number of orders where quantity > 5")
    assert r.table.iloc[0, 0] == (retail_clean["quantity"] > 5).sum()
    r = agent.ask("how many orders where revenue greater than 50000")
    assert r.table.iloc[0, 0] == (retail_clean["revenue"] > 50000).sum()


def test_count_per_group(agent, retail_clean):
    r = agent.ask("how many orders per region")
    assert dict(zip(r.table["region"], r.table["row_count"])) == retail_clean["region"].value_counts().to_dict()


def test_distinct(agent, retail_clean):
    assert agent.ask("How many unique customers?").table.iloc[0, 0] == retail_clean["customer_id"].nunique()
    r = agent.ask("list the categories")
    assert set(r.table["category"]) == set(retail_clean["category"])


def test_correlation(agent, retail_clean):
    r = agent.ask("Correlation between quantity and revenue")
    assert r.table.iloc[0, 0] == pytest.approx(retail_clean["quantity"].corr(retail_clean["revenue"]))


def test_schema_missing_describe(agent):
    assert agent.ask("what columns are there").plan.intent == "schema"
    assert agent.ask("missing values").plan.intent == "missing"
    assert agent.ask("describe unit price").plan.intent == "describe"


def test_raw_sql_and_safety(agent):
    r = agent.ask("SELECT region, COUNT(*) AS n FROM data GROUP BY 1")
    assert r.ok and len(r.table) == 6  # 5 regions + "Unknown"
    for bad in ["SELECT 1; DROP TABLE data", "SELECT * FROM read_csv('/etc/passwd')"]:
        assert not agent.ask(bad).ok


def test_unknown_question_gives_help(agent):
    r = agent.ask("show me the weather")
    assert not r.ok and "Examples" in r.answer


def test_works_on_other_dataset():
    from conftest import DATA

    from analyst.loader import load_path
    from analyst.nlq import DataAnalystAgent

    iris = load_path(DATA / "iris.csv").df
    a = DataAnalystAgent(iris)
    r = a.ask("average petal length by species")
    assert dict(zip(r.table["species"], r.table.iloc[:, 1])) == pytest.approx(
        iris.groupby("species")["petal_length_cm"].mean().to_dict()
    )


@pytest.fixture(scope="module")
def emp_agent():
    from conftest import DATA

    from analyst.cleaning import clean_dataframe
    from analyst.loader import load_path
    from analyst.nlq import DataAnalystAgent

    df = clean_dataframe(load_path(DATA / "employees_sample.xlsx").df)[0]
    return df, DataAnalystAgent(df)


def test_boolean_filter(emp_agent):
    df, a = emp_agent
    assert a.ask("how many employees are remote").table.iloc[0, 0] == int(df["remote"].sum())
    assert a.ask("how many employees are not remote").table.iloc[0, 0] == int((~df["remote"]).sum())


def test_non_additive_measures_are_averaged(emp_agent):
    df, a = emp_agent
    r = a.ask("which department has the highest salary")
    assert "AVG" in r.sql and r.table.iloc[0, 0] == df.groupby("department")["monthly_salary_egp"].mean().idxmax()
    assert "AVG" in a.ask("top 3 departments by performance score").sql
    assert "SUM" in a.ask("total salary by department").sql


def test_describe_by_distribution(emp_agent):
    _, a = emp_agent
    assert a.ask("salary distribution").plan.intent == "describe"
