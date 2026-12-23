"""Natural-language questions -> SQL -> answers, with no paid AI API.

How it works
------------
1. ``parse_question`` reads the question with rules and fuzzy matching:
   it finds the columns mentioned, the aggregation ("average", "total",
   "highest"...), the grouping ("by region", "per month"), filters
   ("in Cairo", "price > 100", "in 2024") and limits ("top 5").
2. The result is a ``QueryPlan``. ``plan_to_sql`` turns the plan into a
   DuckDB SQL query over a table called ``data``.
3. ``DataAnalystAgent.ask`` runs the SQL with DuckDB (external file access
   disabled), and writes a short answer from the actual result rows.

The generated SQL is always shown to the user, so every answer can be
checked. Users can also type their own ``SELECT`` query.
"""

from __future__ import annotations

import difflib
import numbers
import re
from dataclasses import dataclass, field
from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd

from .charts import figure_for_result
from .profiling import BOOLEAN, CATEGORICAL, DATETIME, IDENTIFIER, NUMERIC, TEXT, DatasetProfile, profile_dataset

AGG_WORDS = {
    "avg": ["average", "avg", "mean", "typical"],
    "sum": ["total", "sum", "overall", "combined"],
    "max": ["maximum", "max", "highest", "largest", "biggest", "most expensive", "peak"],
    "min": ["minimum", "min", "lowest", "smallest", "least", "cheapest"],
    "median": ["median"],
    "stddev": ["standard deviation", "std", "stdev", "variability", "spread"],
    "count": ["how many", "number of", "count"],
}
SYNONYMS = {
    "revenue": ["sales", "amount", "income", "turnover", "total_price", "price_total", "sales_amount"],
    "sales": ["revenue", "amount", "turnover"],
    "quantity": ["qty", "units", "items", "count"],
    "price": ["unit_price", "cost", "price_each"],
    "profit": ["margin", "earnings"],
    "customer": ["client", "buyer", "customer_id", "customer_name"],
    "product": ["item", "sku", "product_name"],
    "date": ["order_date", "day", "time", "timestamp", "created_at"],
    "region": ["area", "zone", "governorate", "territory"],
    "city": ["town", "location"],
    "category": ["type", "segment", "class", "group"],
    "age": ["years_old"],
    "salary": ["pay", "wage", "income"],
}
TIME_GRAINS = {
    "day": "day",
    "daily": "day",
    "date": "day",
    "week": "week",
    "weekly": "week",
    "month": "month",
    "monthly": "month",
    "quarter": "quarter",
    "quarterly": "quarter",
    "year": "year",
    "yearly": "year",
    "annual": "year",
    "annually": "year",
}
OPERATORS = [
    (r"(?:greater than or equal to|at least|>=|no less than)", ">="),
    (r"(?:less than or equal to|at most|<=|no more than)", "<="),
    (r"(?:greater than|more than|above|over|>|exceeds?|bigger than|higher than)", ">"),
    (r"(?:less than|below|under|<|lower than|smaller than|fewer than)", "<"),
    (r"(?:not equal to|!=|<>|is not)", "!="),
    (r"(?:equal to|equals|=|==)", "="),
]


class QuestionNotUnderstood(ValueError):
    pass


@dataclass
class Filter:
    column: str
    op: str
    value: object

    def sql(self) -> str:
        col = quote_ident(self.column)
        if isinstance(self.value, bool):
            word = "TRUE" if self.value else "FALSE"
            return f"{col} = {word}" if self.op == "=" else f"{col} != {word}"
        if self.op == "year":
            return f"year({col}) = {int(self.value)}"
        if isinstance(self.value, (int, float)):
            return f"{col} {self.op} {self.value}"
        if self.op in ("=", "!="):
            return f"lower(CAST({col} AS VARCHAR)) {self.op} {quote_literal(str(self.value).lower())}"
        return f"{col} {self.op} {quote_literal(str(self.value))}"

    def describe(self) -> str:
        if self.op == "year":
            return f"{self.column} in {self.value}"
        return f"{self.column} {self.op} {self.value}"


@dataclass
class QueryPlan:
    intent: str  # rows | schema | missing | aggregate | group | top | trend | correlation | distinct | describe | count_distinct | share
    measure: str | None = None
    agg: str | None = None
    group_by: str | None = None
    time_grain: str | None = None
    filters: list[Filter] = field(default_factory=list)
    limit: int | None = None
    order: str = "desc"
    columns: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    question: str
    answer: str
    sql: str | None = None
    table: pd.DataFrame | None = None
    plan: QueryPlan | None = None
    figure: object | None = None
    ok: bool = True


# ------------------------------------------------------------- helpers
def quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _norm(text: str) -> str:
    text = text.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.<>=!%]", " ", text)).strip()


def _plural_variants(w: str) -> list[str]:
    if w.endswith("ies"):
        return [w[:-3] + "y"]
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        return [w[:-1] + "ies"]
    if w.endswith("s"):
        return [w[:-1]]
    return [w + "s", w + "es"]


def _words(col: str) -> str:
    """'TotalPrice' / 'total_price' -> 'total price'."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(col))
    return _norm(spaced)


class ColumnMatcher:
    """Finds which columns a piece of text refers to."""

    def __init__(self, columns: list[str]):
        self.columns = list(columns)
        self.forms: dict[str, str] = {}
        for c in self.columns:
            w = _words(c)
            self.forms[w] = c
            for variant in _plural_variants(w):
                self.forms.setdefault(variant, c)
        self._add_partial_forms()
        for key, alts in SYNONYMS.items():
            for alt in [key] + alts:
                target = self.forms.get(_words(alt))
                if target:
                    for a in [key] + alts:
                        self.forms.setdefault(_words(a), target)
                        for variant in _plural_variants(_words(a)):
                            self.forms.setdefault(variant, target)
                    break

    _STOP = {
        "id",
        "cm",
        "mm",
        "kg",
        "no",
        "num",
        "nr",
        "the",
        "of",
        "in",
        "by",
        "per",
        "and",
        "egp",
        "usd",
        "pct",
        "is",
        "a",
        "at",
        "to",
        "for",
        "on",
    } | {w for ws in AGG_WORDS.values() for w in ws}

    def _add_partial_forms(self) -> None:
        """Let 'petal length' find 'petal_length_cm' and 'age' find 'customer_age'.

        Only phrases that point to exactly one column are added, and exact
        column names always win.
        """
        owners: dict[str, set[str]] = {}
        for c in self.columns:
            words = _words(c).split()
            for i in range(len(words)):
                for j in range(i + 1, len(words) + 1):
                    phrase = words[i:j]
                    if len(phrase) == len(words):
                        continue
                    if len(phrase) == 1 and (phrase[0] in self._STOP or len(phrase[0]) < 3 or phrase[0].isdigit()):
                        continue
                    owners.setdefault(" ".join(phrase), set()).add(c)
        for phrase, cols in owners.items():
            if len(cols) == 1:
                col = next(iter(cols))
                self.forms.setdefault(phrase, col)
                for variant in _plural_variants(phrase):
                    self.forms.setdefault(variant, col)

    def find_all(self, text: str) -> list[tuple[int, str]]:
        """All columns mentioned in text, as (position, column), longest forms first."""
        t = " " + _norm(text) + " "
        found: list[tuple[int, int, str]] = []
        taken: list[tuple[int, int]] = []
        for form in sorted(self.forms, key=len, reverse=True):
            for m in re.finditer(r"(?<=\s)" + re.escape(form) + r"(?=\s)", t):
                span = (m.start(), m.end())
                if any(a < span[1] and span[0] < b for a, b in taken):
                    continue
                taken.append(span)
                found.append((m.start(), len(form), self.forms[form]))
        found.sort()
        out, seen = [], set()
        for pos, _, col in found:
            if col not in seen:
                out.append((pos, col))
                seen.add(col)
        return out

    def best(self, phrase: str, candidates: list[str] | None = None, cutoff: float = 0.72) -> str | None:
        phrase = _norm(phrase)
        if not phrase:
            return None
        pool = {f: c for f, c in self.forms.items() if candidates is None or c in candidates}
        if phrase in pool:
            return pool[phrase]
        hit = difflib.get_close_matches(phrase, list(pool), n=1, cutoff=cutoff)
        if hit:
            return pool[hit[0]]
        # try each word of the phrase
        for word in sorted(phrase.split(), key=len, reverse=True):
            if len(word) < 3:
                continue
            hit = difflib.get_close_matches(word, list(pool), n=1, cutoff=0.85)
            if hit:
                return pool[hit[0]]
        return None


# ---------------------------------------------------------------- parser
class QuestionParser:
    def __init__(self, df: pd.DataFrame, profile: DatasetProfile):
        self.df = df
        self.profile = profile
        self.types = profile.types()
        self.matcher = ColumnMatcher(list(df.columns))
        self.numeric = [c for c, t in self.types.items() if t == NUMERIC]
        self.categorical = [c for c, t in self.types.items() if t in (CATEGORICAL, BOOLEAN)]
        self.datetime = [c for c, t in self.types.items() if t == DATETIME]
        self.groupable = [
            c for c, t in self.types.items() if t in (CATEGORICAL, BOOLEAN, TEXT, IDENTIFIER, DATETIME)
        ] + [c for c in self.numeric if df[c].nunique() <= 25]
        self._value_index = self._build_value_index()

    def _build_value_index(self) -> dict[str, tuple[str, str]]:
        index: dict[str, tuple[str, str]] = {}
        for c in self.categorical + [c for c, t in self.types.items() if t == TEXT]:
            vals = self.df[c].dropna().astype(str).unique()
            if len(vals) > 500:
                continue
            for v in vals:
                key = _norm(v)
                if len(key) >= 2 and not key.isdigit():
                    index.setdefault(key, (c, v))
        return index

    # -- pieces ------------------------------------------------------
    @staticmethod
    def _has(q: str, words: list[str]) -> bool:
        return any(re.search(r"\b" + re.escape(w) + r"\b", q) for w in words)

    def _agg(self, q: str) -> str | None:
        for agg in ("stddev", "median", "avg", "sum", "max", "min"):
            if self._has(q, AGG_WORDS[agg]):
                return agg
        return None

    def _limit(self, q: str) -> tuple[int | None, str]:
        m = re.search(r"\b(top|best|first|highest|largest|bottom|worst|last|lowest|smallest)\s+(\d{1,3})\b", q)
        if m:
            order = "asc" if m.group(1) in ("bottom", "worst", "lowest", "smallest") else "desc"
            return int(m.group(2)), order
        m = re.search(r"\b(\d{1,3})\s+(?:most|best|top|highest|biggest)\b", q)
        if m:
            return int(m.group(1)), "desc"
        m = re.search(r"\b(\d{1,3})\s+(?:least|worst|lowest|bottom)\b", q)
        if m:
            return int(m.group(1)), "asc"
        if re.search(r"\b(which|what)\b.*\b(highest|most|best|largest|biggest|top|maximum)\b", q):
            return 1, "desc"
        if re.search(r"\b(which|what)\b.*\b(lowest|least|worst|smallest|fewest|minimum)\b", q):
            return 1, "asc"
        return None, "desc"

    def _group(self, q: str) -> tuple[str | None, str | None]:
        """Return (group column, time grain)."""
        for word, grain in TIME_GRAINS.items():
            if (
                re.search(r"\b(by|per|each|every|over|across)\s+" + word + r"\b", q)
                or re.search(r"\b" + word + r"\b", q)
                and word in ("monthly", "weekly", "daily", "yearly", "quarterly", "annual", "annually")
            ):
                if self.datetime:
                    mentioned = [c for _, c in self.matcher.find_all(q) if c in self.datetime]
                    return (mentioned[0] if mentioned else self.datetime[0]), grain
        if re.search(r"\bover time\b|\btrend\b", q) and self.datetime:
            return self.datetime[0], None
        agg_words = {w for ws in AGG_WORDS.values() for w in ws}
        for m in re.finditer(
            r"\b(?:by|per|for each|for every|each|across|grouped by|group by|split by|broken down by|in each)\s+([a-z0-9 _]+)",
            q,
        ):
            tail = m.group(1)
            if tail.split()[0] in agg_words or tail.startswith(("number of", "how many")):
                continue  # "top 5 products by average rating" ranks, it does not group
            hits = [c for pos, c in self.matcher.find_all(tail) if pos <= 2]
            if hits:
                if hits[0] in self.groupable:
                    return hits[0], None
                continue
            first = " ".join(tail.split()[:2])
            col = self.matcher.best(first, self.groupable)
            if col:
                return col, None
        return None, None

    def _filters(self, q: str, exclude: set[str]) -> list[Filter]:
        filters: list[Filter] = []
        # numeric comparisons: "<column> <op> <number>"
        for pattern, op in OPERATORS:
            for m in re.finditer(
                r"([a-z][a-z0-9 _]{1,40}?)\s+(?:is\s+|are\s+|was\s+)?" + pattern + r"\s+\$?(-?\d[\d,]*\.?\d*)", q
            ):
                col = None
                for _, c in reversed(self.matcher.find_all(m.group(1))):
                    if c in self.numeric:
                        col = c
                        break
                if col:
                    value = float(m.group(2).replace(",", ""))
                    value = int(value) if value.is_integer() else value
                    if not any(f.column == col and f.op == op for f in filters):
                        filters.append(Filter(col, op, value))
        # years: "in 2024"
        if self.datetime:
            for m in re.finditer(r"\b(?:in|during|for|of)\s+((?:19|20)\d{2})\b", q):
                filters.append(Filter(self.datetime[0], "year", int(m.group(1))))
        # categorical values mentioned anywhere in the question
        nq = " " + _norm(q) + " "
        for key in sorted(self._value_index, key=len, reverse=True):
            col, raw = self._value_index[key]
            if col in exclude:
                continue
            if re.search(r"(?<=\s)" + re.escape(key) + r"(?=\s)", nq):
                if not any(f.column == col for f in filters):
                    negate = re.search(r"\b(?:not|except|excluding|other than)\s+" + re.escape(key) + r"\b", nq)
                    filters.append(Filter(col, "!=" if negate else "=", raw))
                nq = nq.replace(" " + key + " ", " ")
        return filters

    # -- main --------------------------------------------------------
    def parse(self, question: str) -> QueryPlan:
        q = _norm(question)
        if not q:
            raise QuestionNotUnderstood("Please type a question.")

        if re.search(r"\b(what|which|list|show)\b.*\bcolumns?\b|\bschema\b|\bfields\b", q):
            return QueryPlan("schema")
        if re.search(r"\bmissing\b|\bnull\b|\bempty values\b|\bnan\b", q) and not self._group(q)[0]:
            cols = [c for _, c in self.matcher.find_all(q)]
            return QueryPlan("missing", columns=cols)
        if re.search(
            r"\bhow many (rows|records|entries|lines|observations)\b|\bnumber of (rows|records)\b|\brow count\b|\bsize of (the )?data",
            q,
        ):
            plan = QueryPlan("rows")
            plan.filters = self._filters(q, set())
            return plan
        if re.search(r"\bcorrelat|\brelationship between\b|\brelated to\b|\bassociation between\b", q):
            cols = [c for _, c in self.matcher.find_all(q) if c in self.numeric]
            if len(cols) >= 2:
                return QueryPlan("correlation", columns=cols[:2])
            return QueryPlan("correlation", columns=self.numeric[:8], notes=["Showing all numeric correlations."])

        mentioned = [c for _, c in self.matcher.find_all(q)]
        group_by, grain = self._group(q)
        limit, order = self._limit(q)
        agg = self._agg(q)

        if re.search(r"\b(describe|summary|summarize|statistics|stats|distribution|spread of)\b", q):
            cols = [c for c in mentioned if c != group_by] or self.numeric[:1]
            if cols and not group_by:
                return QueryPlan("describe", columns=cols[:1])

        if re.search(r"\b(unique|distinct|different)\b", q) and re.search(r"\bhow many|\bnumber of|\bcount\b", q):
            target = next((c for c in mentioned if c != group_by), None)
            if target:
                plan = QueryPlan("count_distinct", measure=target, group_by=group_by, time_grain=grain)
                plan.filters = self._filters(q, {target, group_by} - {None})
                return plan
        if re.search(r"\b(list|show|what are)\b.*\b(unique|distinct|different|all)?\b", q) and not agg and not group_by:
            cat = next((c for c in mentioned if c in self.categorical or self.types.get(c) in (TEXT, IDENTIFIER)), None)
            if cat and limit is None and not re.search(r"\bhow many\b", q):
                return QueryPlan("distinct", columns=[cat])

        share = bool(re.search(r"\b(share|percentage|percent|proportion|contribution)\b", q))
        is_count = bool(re.search(r"\bhow many\b|\bnumber of\b|\bcount\b|\bfrequency\b", q))

        if limit and group_by in self.numeric:
            # "top 5 products by rating": rating is the ranking measure, products the group
            others = [c for c in mentioned if c != group_by and c in self.groupable and c not in self.numeric]
            if others:
                group_by = others[0]

        filters = self._filters(q, {group_by} - {None})
        # boolean columns mentioned without a comparison: "how many employees are remote"
        for c in mentioned:
            if self.types.get(c) == BOOLEAN and c != group_by and not any(f.column == c for f in filters):
                negated = re.search(r"\b(not|non|without)\s+" + re.escape(_words(c)), q)
                filters.append(Filter(c, "=", not negated))
        num_filter_cols = {
            f.column
            for f in filters
            if isinstance(f.value, (int, float)) and not isinstance(f.value, bool) and f.op != "year"
        }
        filter_cols = {f.column for f in filters}

        candidates = [c for c in mentioned if c in self.numeric and c != group_by]
        measure = next((c for c in candidates if c not in num_filter_cols), None)
        if measure is None and candidates and not is_count:
            measure = candidates[0]

        if group_by is None and limit and (measure or is_count):
            # "which region has the highest sales" -> group by the non-measure column mentioned
            cands = [
                c
                for c in mentioned
                if c != measure and c in self.groupable and c not in filter_cols and c not in self.numeric
            ]
            if cands:
                group_by = cands[0]
                filters = [f for f in filters if f.column != group_by]

        if is_count and not measure:
            if group_by is None:
                cands = [c for c in mentioned if c in self.groupable and c not in filter_cols]
                if cands and re.search(r"\b(per|by|each|across)\b", q):
                    group_by = cands[-1]
            plan = QueryPlan(
                "group" if group_by else "rows",
                agg="count",
                group_by=group_by,
                time_grain=grain,
                filters=filters,
                limit=limit,
                order=order,
            )
            if share and group_by:
                plan.intent = "share"
            if grain:
                plan.intent = "trend"
            return plan

        if measure is None:
            if agg in (None, "count") and not group_by:
                raise QuestionNotUnderstood(
                    "I couldn't find a column in your question. Try naming a column, e.g. "
                    + (
                        f"'average {self.profile.main_measure()} by {self.categorical[0]}'."
                        if self.numeric and self.categorical
                        else "'how many rows'."
                    )
                )
            if not self.numeric:
                raise QuestionNotUnderstood("This dataset has no numeric columns to aggregate.")
            measure = self.profile.main_measure() or self.numeric[0]
            note = [f"No measure named; used '{measure}'."]
        else:
            note = []

        if agg in (None, "count"):
            # Add up money and counts; average scores, prices, ages and measurements.
            additive = is_additive(measure)
            if share or (additive and (group_by or self._has(q, ["total"]))):
                agg = "sum"
            else:
                agg = "avg"
        if limit and group_by and agg in ("max", "min") and not re.search(r"\b(maximum|minimum|max|min)\b", q):
            # "which region has the highest sales" ranks regions by total sales,
            # it does not ask for the single largest sale.
            agg = "sum" if is_additive(measure) else "avg"

        if grain or (group_by and group_by in self.datetime):
            intent = "trend"
            grain = grain or "month"
        elif share and group_by:
            intent = "share"
        elif group_by and limit:
            intent = "top"
        elif group_by:
            intent = "group"
        else:
            intent = "aggregate"
        return QueryPlan(
            intent,
            measure=measure,
            agg=agg,
            group_by=group_by,
            time_grain=grain,
            filters=filters,
            limit=limit,
            order=order,
            notes=note,
        )


ADDITIVE_HINTS = (
    "revenue",
    "sales",
    "amount",
    "quantity",
    "qty",
    "units",
    "count",
    "total",
    "profit",
    "cost",
    "spend",
    "income",
    "orders",
    "volume",
    "views",
    "visits",
    "clicks",
    "budget",
    "paid",
    "value",
)
NON_ADDITIVE_HINTS = ("rate", "ratio", "score", "rating", "age", "price", "pct", "percent", "avg", "mean")


def is_additive(column: str) -> bool:
    """Is summing this column meaningful? (revenue yes, rating or age no)"""
    words = _words(column).split()
    if any(w.startswith(NON_ADDITIVE_HINTS) for w in words):
        return False
    return any(h in " ".join(words) for h in ADDITIVE_HINTS)


# ----------------------------------------------------------------- SQL
_AGG_SQL = {
    "avg": "AVG({})",
    "sum": "SUM({})",
    "max": "MAX({})",
    "min": "MIN({})",
    "median": "MEDIAN({})",
    "stddev": "STDDEV_SAMP({})",
    "count": "COUNT(*)",
}
_AGG_LABEL = {
    "avg": "average",
    "sum": "total",
    "max": "maximum",
    "min": "minimum",
    "median": "median",
    "stddev": "standard deviation",
    "count": "count",
}


def _where(filters: list[Filter]) -> str:
    return (" WHERE " + " AND ".join(f.sql() for f in filters)) if filters else ""


def plan_to_sql(plan: QueryPlan, table: str = "data") -> str:
    w = _where(plan.filters)
    if plan.intent == "rows" and not plan.group_by:
        return f"SELECT COUNT(*) AS row_count FROM {table}{w}"
    if plan.intent == "count_distinct":
        m = quote_ident(plan.measure)
        if plan.group_by:
            g = quote_ident(plan.group_by)
            return (
                f"SELECT {g}, COUNT(DISTINCT {m}) AS distinct_{_safe(plan.measure)} FROM {table}{w} "
                f"GROUP BY {g} ORDER BY 2 DESC"
            )
        return f"SELECT COUNT(DISTINCT {m}) AS distinct_{_safe(plan.measure)} FROM {table}{w}"
    if plan.intent == "distinct":
        c = quote_ident(plan.columns[0])
        return f"SELECT {c}, COUNT(*) AS rows FROM {table}{w} GROUP BY {c} ORDER BY rows DESC LIMIT 100"

    agg_expr = _AGG_SQL[plan.agg].format(quote_ident(plan.measure) if plan.measure else "*")
    label = "row_count" if plan.agg == "count" else f"{plan.agg}_{_safe(plan.measure)}"

    if plan.intent == "aggregate":
        return f"SELECT {agg_expr} AS {label} FROM {table}{w}"
    if plan.intent == "trend":
        g = quote_ident(plan.group_by)
        grain = plan.time_grain or "month"
        not_null = f"{g} IS NOT NULL"
        w2 = (w + " AND " + not_null) if w else (" WHERE " + not_null)
        return (
            f"SELECT date_trunc('{grain}', {g}) AS period, {agg_expr} AS {label} FROM {table}{w2} "
            f"GROUP BY period ORDER BY period"
        )
    g = quote_ident(plan.group_by)
    if plan.intent == "share":
        return (
            f"SELECT {g}, {agg_expr} AS {label}, "
            f"ROUND(100.0 * {agg_expr} / SUM({agg_expr}) OVER (), 2) AS share_pct "
            f"FROM {table}{w} GROUP BY {g} ORDER BY {label} DESC"
        )
    order = "ASC" if plan.order == "asc" else "DESC"
    sql = f"SELECT {g}, {agg_expr} AS {label} FROM {table}{w} GROUP BY {g} ORDER BY {label} {order}"
    if plan.limit:
        sql += f" LIMIT {int(plan.limit)}"
    return sql


def _safe(name: str | None) -> str:
    return re.sub(r"\W+", "_", str(name)).strip("_").lower() or "value"


# --------------------------------------------------------------- answers
def _fmt(v, grain: str | None = None) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "no value"
    if isinstance(v, (pd.Timestamp, datetime, date)):
        v = pd.Timestamp(v)
        if grain == "year":
            return f"{v.year}"
        if grain == "quarter":
            return f"{v.year}-Q{v.quarter}"
        if grain == "month":
            return v.strftime("%b %Y")
        return v.strftime("%Y-%m-%d")
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    if isinstance(v, numbers.Real):
        v = float(v)
        if v.is_integer() and abs(v) < 1e15:
            return f"{int(v):,}"
        return f"{v:,.2f}"
    return str(v)


def _filter_text(plan: QueryPlan) -> str:
    return (" where " + " and ".join(f.describe() for f in plan.filters)) if plan.filters else ""


def write_answer(plan: QueryPlan, table: pd.DataFrame) -> str:
    ft = _filter_text(plan)
    if table.empty:
        return f"No rows match{ft or ' the question'}."
    if plan.intent == "rows" and not plan.group_by:
        return f"There are **{_fmt(table.iloc[0, 0])}** rows{ft}."
    if plan.intent == "count_distinct" and not plan.group_by:
        return f"There are **{_fmt(table.iloc[0, 0])}** distinct values of '{plan.measure}'{ft}."
    if plan.intent == "distinct":
        n = len(table)
        sample = ", ".join(str(v) for v in table.iloc[:8, 0])
        return f"'{plan.columns[0]}' has {n}{'+' if n == 100 else ''} distinct values. Most common: {sample}."
    label = _AGG_LABEL.get(plan.agg, plan.agg or "")
    what = "number of rows" if plan.agg == "count" else f"{label} {plan.measure}"
    if plan.intent == "aggregate":
        return f"The {what}{ft} is **{_fmt(table.iloc[0, 0])}**."
    vcol = table.columns[1]
    if plan.intent == "trend":
        first, last = table.iloc[0], table.iloc[-1]
        peak = table.loc[table[vcol].idxmax()]
        change = ""
        if pd.notna(first[vcol]) and first[vcol]:
            change = (
                f" ({(last[vcol] - first[vcol]) / abs(first[vcol]) * 100:+.1f}% from first to last {plan.time_grain})"
            )
        g = plan.time_grain
        return (
            f"{what.capitalize()} per {g}{ft}: {len(table)} periods. "
            f"Highest in {_fmt(peak['period'], g)} with **{_fmt(peak[vcol])}**; "
            f"latest ({_fmt(last['period'], g)}) is {_fmt(last[vcol])}{change}."
        )
    top = table.iloc[0]
    if plan.intent == "share":
        return (
            f"'{top.iloc[0]}' has the largest share of {what}: **{_fmt(top['share_pct'])}%** "
            f"({_fmt(top[vcol])}) across {len(table)} groups{ft}."
        )
    if plan.intent == "top" and plan.limit == 1:
        word = "highest" if plan.order == "desc" else "lowest"
        return f"**{top.iloc[0]}** has the {word} {what}{ft}: **{_fmt(top[vcol])}**."
    if plan.intent == "top":
        names = ", ".join(f"{r.iloc[0]} ({_fmt(r[vcol])})" for _, r in table.iterrows())
        return f"{'Top' if plan.order == 'desc' else 'Bottom'} {len(table)} by {what}{ft}: {names}."
    bottom = table.iloc[-1]
    return (
        f"{what.capitalize()} by {plan.group_by}{ft}: **{top.iloc[0]}** is highest with {_fmt(top[vcol])}, "
        f"**{bottom.iloc[0]}** is lowest with {_fmt(bottom[vcol])} ({len(table)} groups)."
    )


# ----------------------------------------------------------------- agent
EXAMPLES = [
    "How many rows are there?",
    "What is the average {num}?",
    "Total {num} by {cat}",
    "Top 5 {cat} by {num}",
    "Which {cat} has the highest {num}?",
    "Monthly {num}",
    "Share of {num} by {cat}",
    "Correlation between {num} and {num2}",
    "How many unique {cat}?",
    "Describe {num}",
]


class DataAnalystAgent:
    """Answers questions about one DataFrame."""

    def __init__(self, df: pd.DataFrame, profile: DatasetProfile | None = None):
        self.df = df
        self.profile = profile or profile_dataset(df)
        self.parser = QuestionParser(df, self.profile)
        self._con = duckdb.connect(database=":memory:")
        self._con.register("data", self._typed_frame())
        self._con.execute("SET enable_external_access = false")
        self._con.execute("SET lock_configuration = true")

    def _typed_frame(self) -> pd.DataFrame:
        from .profiling import coerce_datetime, coerce_numeric

        out = self.df.copy()
        for c, t in self.profile.types().items():
            if t == NUMERIC and not pd.api.types.is_numeric_dtype(out[c]):
                out[c] = coerce_numeric(out[c])
            elif t == DATETIME and not pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = coerce_datetime(out[c])
        return out

    def example_questions(self) -> list[str]:
        num = self.profile.numeric_by_importance()
        cat = sorted(
            [c for c in self.parser.categorical if 1 < self.df[c].nunique() <= 30], key=lambda c: -self.df[c].nunique()
        )
        out = []
        for e in EXAMPLES:
            if "{num2}" in e and len(num) < 2:
                continue
            if "{num}" in e and not num or "{cat}" in e and not cat:
                continue
            if e.startswith("Monthly") and not self.parser.datetime:
                continue
            c = cat[0] if cat else ""
            if c and ("Top 5" in e or "unique" in e) and not c.endswith("s"):
                c = _plural_variants(c)[0]  # "Top 5 products", "How many unique products?"
            out.append(e.format(num=num[0] if num else "", num2=num[1] if len(num) > 1 else "", cat=c))
        return out

    def run_sql(self, sql: str) -> pd.DataFrame:
        stripped = sql.strip().rstrip(";")
        if not re.match(r"(?is)^\s*(select|with)\b", stripped) or ";" in stripped:
            raise ValueError("Only a single SELECT query is allowed.")
        return self._con.execute(stripped).fetchdf()

    def ask(self, question: str) -> AnswerResult:
        if re.match(r"(?is)^\s*(select|with)\b", question.strip()):
            try:
                table = self.run_sql(question)
            except Exception as exc:
                return AnswerResult(question, f"SQL error: {exc}", sql=question, ok=False)
            return AnswerResult(
                question,
                f"Query returned {len(table):,} rows.",
                sql=question,
                table=table,
                figure=figure_for_result(table, "Query result"),
            )
        try:
            plan = self.parser.parse(question)
        except QuestionNotUnderstood as exc:
            return AnswerResult(
                question, str(exc) + "\n\nExamples: " + " · ".join(self.example_questions()[:5]), ok=False
            )

        if plan.intent == "schema":
            table = self.profile.summary_table()
            return AnswerResult(
                question,
                f"The dataset has {self.profile.columns} columns and {self.profile.rows:,} rows.",
                table=table,
                plan=plan,
            )
        if plan.intent == "missing":
            tbl = self.profile.summary_table()[["column", "missing", "missing_%"]]
            if plan.columns:
                tbl = tbl[tbl["column"].isin(plan.columns)]
            tbl = tbl.sort_values("missing", ascending=False, ignore_index=True)
            total = int(tbl["missing"].sum())
            worst = tbl.iloc[0] if len(tbl) else None
            text = f"{total:,} missing values" + (
                f"; most in '{worst['column']}' ({int(worst['missing']):,}, {worst['missing_%']}%)."
                if worst is not None and total
                else "."
            )
            return AnswerResult(question, text, table=tbl, plan=plan)
        if plan.intent == "describe":
            col = plan.columns[0]
            s = self._typed_frame()[col]
            desc = s.describe().to_frame("value").reset_index().rename(columns={"index": "statistic"})
            if pd.api.types.is_numeric_dtype(s):
                text = (
                    f"'{col}': mean {_fmt(s.mean())}, median {_fmt(s.median())}, "
                    f"range {_fmt(s.min())} to {_fmt(s.max())}, {int(s.isna().sum())} missing."
                )
            else:
                vc = s.value_counts()
                text = f"'{col}': {s.nunique()} distinct values; most common is '{vc.index[0]}' ({vc.iloc[0]:,} rows)."
            return AnswerResult(question, text, table=desc, plan=plan)
        if plan.intent == "correlation":
            cols = plan.columns
            frame = self._typed_frame()[cols]
            if len(cols) == 2:
                r = frame.corr().iloc[0, 1]
                strength = (
                    "very strong"
                    if abs(r) >= 0.8
                    else "strong"
                    if abs(r) >= 0.6
                    else "moderate"
                    if abs(r) >= 0.4
                    else "weak"
                    if abs(r) >= 0.2
                    else "very weak or no"
                )
                direction = "positive" if r > 0 else "negative"
                sql = f"SELECT corr({quote_ident(cols[0])}, {quote_ident(cols[1])}) AS pearson_r FROM data"
                table = self.run_sql(sql)
                return AnswerResult(
                    question,
                    f"The correlation between '{cols[0]}' and '{cols[1]}' is **{r:.3f}**: "
                    f"a {strength} {direction} linear relationship.",
                    sql=sql,
                    table=table,
                    plan=plan,
                )
            table = frame.corr().round(3).reset_index().rename(columns={"index": "column"})
            return AnswerResult(question, "Correlation matrix of the numeric columns.", table=table, plan=plan)

        sql = plan_to_sql(plan)
        try:
            table = self.run_sql(sql)
        except Exception as exc:  # should not happen for generated SQL, but never crash the UI
            return AnswerResult(question, f"I built a query but it failed: {exc}", sql=sql, plan=plan, ok=False)
        answer = write_answer(plan, table)
        if plan.notes:
            answer += "\n\n_" + " ".join(plan.notes) + "_"
        title = question if len(question) < 70 else question[:67] + "..."
        return AnswerResult(question, answer, sql=sql, table=table, plan=plan, figure=figure_for_result(table, title))
