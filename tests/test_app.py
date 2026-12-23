"""Integration tests: run the real Streamlit script headlessly with AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def at():
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    return app


def test_app_loads_sample_without_errors(at):
    assert not at.exception
    assert at.title[0].value == "📊 AI Data Analyst" or any("retail" in t.value for t in at.title)
    assert len(at.tabs) == 6
    assert any("Quality score" in m.value for m in at.markdown)


@pytest.mark.parametrize(
    "sample", ["Iris flowers (real, Fisher 1936)", "Employees (synthetic, Excel)", "Orders (synthetic, JSON)"]
)
def test_each_sample_renders(at, sample):
    at.selectbox(key="sample").select(sample).run()
    assert not at.exception


def test_chat_question_answers(at):
    at.chat_input[0].set_value("Top 3 products by revenue").run()
    assert not at.exception
    answers = [m.value for m in at.markdown if "Top 3 by total revenue" in m.value]
    assert answers and "Laptop" in answers[0]


def test_raw_mode(at):
    at.toggle[0].set_value(False).run()
    assert not at.exception


def test_report_button_and_example_question(at):
    report_btn = next(b for b in at.button if b.label == "Build the full HTML report")
    report_btn.click().run()
    assert not at.exception
    assert any("Report ready" in s.value for s in at.success)
    example = next(b for b in at.button if b.label.startswith("Total revenue by"))
    example.click().run()
    assert not at.exception
    assert any("Total revenue by" in m.value and "highest" in m.value for m in at.markdown)
