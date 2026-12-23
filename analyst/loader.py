"""Load tabular files (CSV, Excel, JSON) into pandas DataFrames.

The loader accepts either a filesystem path or raw bytes plus a file name
(which is what a web upload gives us). It validates size and format and
raises ``DataLoadError`` with a human-readable message on failure, so the
UI can show the reason instead of a stack trace.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json"}
MAX_FILE_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_ROWS = 2_000_000
_ENCODINGS = ("utf-8", "utf-8-sig", "cp1256", "latin-1")


class DataLoadError(ValueError):
    """Raised when a file cannot be turned into a usable table."""


@dataclass
class LoadedDataset:
    df: pd.DataFrame
    name: str
    file_format: str
    encoding: str | None = None
    sheet: str | None = None


def _read_text_table(raw: bytes, sep: str | None) -> tuple[pd.DataFrame, str]:
    last_error: Exception | None = None
    for enc in _ENCODINGS:
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
        except Exception as exc:  # pandas raises many parser error types
            raise DataLoadError(f"Could not parse the file as a table: {exc}") from exc
        return df, enc
    raise DataLoadError(f"Unknown text encoding ({last_error}).")


def _read_json(raw: bytes) -> pd.DataFrame:
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        # Maybe JSON Lines (one object per line)
        try:
            return pd.read_json(io.BytesIO(raw), lines=True)
        except ValueError as exc:
            raise DataLoadError(f"Invalid JSON: {exc}") from exc
    if isinstance(payload, list):
        return pd.json_normalize(payload)
    if isinstance(payload, dict):
        # {"data": [...]} or {"records": [...]} style wrappers
        for value in payload.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return pd.json_normalize(value)
        return pd.json_normalize(payload)
    raise DataLoadError("JSON must contain a list of records or an object.")


def load_bytes(raw: bytes, filename: str, sheet: str | int | None = 0) -> LoadedDataset:
    """Load a dataset from raw bytes. ``filename`` decides the format."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"Unsupported file type '{ext or 'none'}'. Use CSV, TSV, Excel (.xlsx/.xls) or JSON.")
    if not raw:
        raise DataLoadError("The file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise DataLoadError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")

    encoding = None
    sheet_name = None
    if ext in {".csv", ".txt"}:
        df, encoding = _read_text_table(raw, sep=None)  # sniff , ; | tab
        fmt = "csv"
    elif ext == ".tsv":
        df, encoding = _read_text_table(raw, sep="\t")
        fmt = "tsv"
    elif ext in {".xlsx", ".xls"}:
        try:
            book = pd.read_excel(io.BytesIO(raw), sheet_name=None)
        except Exception as exc:
            raise DataLoadError(f"Could not read the Excel file: {exc}") from exc
        if not book:
            raise DataLoadError("The workbook has no sheets.")
        names = list(book)
        if isinstance(sheet, int):
            sheet_name = names[min(sheet, len(names) - 1)]
        elif sheet in book:
            sheet_name = sheet
        else:
            sheet_name = names[0]
        df = book[sheet_name]
        fmt = "excel"
    else:
        df = _read_json(raw)
        fmt = "json"

    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty or df.shape[1] == 0:
        raise DataLoadError("No data rows were found in the file.")
    if len(df) > MAX_ROWS:
        raise DataLoadError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    df = df.reset_index(drop=True)
    return LoadedDataset(df=df, name=Path(filename).stem, file_format=fmt, encoding=encoding, sheet=sheet_name)


def load_path(path: str | Path, sheet: str | int | None = 0) -> LoadedDataset:
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"File not found: {path}")
    return load_bytes(path.read_bytes(), path.name, sheet=sheet)


def excel_sheet_names(raw: bytes) -> list[str]:
    try:
        return list(pd.ExcelFile(io.BytesIO(raw)).sheet_names)
    except Exception:
        return []
