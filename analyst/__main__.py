"""Command line: build a report without opening the web app.

python -m analyst data/retail_sales_sample.csv --out report.html
python -m analyst data/retail_sales_sample.csv --ask "Top 5 products by revenue"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import DataAnalystAgent, DataLoadError, clean_dataframe, load_path, profile_dataset
from .eda import generate_insights
from .report import build_html_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analyst", description="Profile, clean and question a dataset.")
    ap.add_argument("file", help="CSV, Excel or JSON file")
    ap.add_argument("--raw", action="store_true", help="skip cleaning")
    ap.add_argument("--out", help="write an HTML report to this path")
    ap.add_argument("--clean-csv", help="write the cleaned data to this CSV path")
    ap.add_argument("--ask", action="append", default=[], help="question to answer (can repeat)")
    args = ap.parse_args(argv)

    try:
        ds = load_path(args.file)
    except DataLoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    df, log = (ds.df, None) if args.raw else clean_dataframe(ds.df)
    profile = profile_dataset(df)
    print(f"{ds.name}: {profile.rows:,} rows x {profile.columns} columns, quality {profile.quality['score']}/100")
    if log is not None:
        for step in log.steps:
            print(f"  cleaned: {step['detail']} ({step['affected']})")
    print("\nInsights:")
    for ins in generate_insights(df, profile):
        print(f"  - [{ins['category']}] {ins['text']}")
    if args.ask:
        agent = DataAnalystAgent(df, profile)
        for q in args.ask:
            r = agent.ask(q)
            print(f"\nQ: {q}\nA: {r.answer.replace('**', '')}")
            if r.sql:
                print(f"SQL: {r.sql}")
    if args.clean_csv:
        df.to_csv(args.clean_csv, index=False)
        print(f"\nCleaned data written to {args.clean_csv}")
    if args.out:
        Path(args.out).write_text(build_html_report(df, profile, ds.name, log), encoding="utf-8")
        print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
