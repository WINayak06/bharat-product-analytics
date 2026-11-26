"""
Run the labelled queries in sql/*.sql against data/bharat_app.db.

Each query in a .sql file is preceded by a header comment such as
`-- [1.4] Head-to-head contrasts ...`. This module splits a file into
statements keyed by that label, so analysis code can run the exact SQL that
lives in the repo instead of copying it.

Library use:
    from run_sql import connect, query
    con = connect()
    df = query(con, "1.4")             # by label, any file in sql/

CLI:
    python sql/run_sql.py                         # run every sql/*.sql file
    python sql/run_sql.py sql/03_stickiness_and_rca.sql
"""
from __future__ import annotations

import re
import sqlite3
import sys
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd

SQL_DIR = Path(__file__).resolve().parent
DB_PATH = SQL_DIR.parent / "data" / "bharat_app.db"
LABEL_RE = re.compile(r"\s*--\s*\[(\d+\.\d+)\]\s*(.*)")


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Read-only connection, so analysis code can never modify the DB."""
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found; run `python data/generate_data.py` first")
    return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)


def parse_sql_file(path: Path) -> list[tuple[str, str, str]]:
    """Return [(label_id, title, sql), ...] for every statement in the file."""
    out, buf, label, title = [], "", None, ""
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        m = LABEL_RE.match(line)
        if m:
            label, title = m.group(1), m.group(2).strip()
        buf += line
        if sqlite3.complete_statement(buf):
            if re.sub(r"--[^\n]*", "", buf).strip():
                out.append((label, title, buf))
            buf, label, title = "", None, ""
    return out


@lru_cache(maxsize=None)
def _catalog() -> dict[str, tuple[str, str]]:
    catalog = {}
    for path in sorted(SQL_DIR.glob("*.sql")):
        for label, title, sql in parse_sql_file(path):
            if label is not None:
                catalog[label] = (title, sql)
    return catalog


def query(con: sqlite3.Connection, label: str) -> pd.DataFrame:
    """Execute the query labelled `label` (e.g. "2.1") from sql/*.sql."""
    try:
        _, sql = _catalog()[label]
    except KeyError:
        raise KeyError(f"no query labelled [{label}] in {SQL_DIR}") from None
    return pd.read_sql_query(sql, con)


def title(label: str) -> str:
    return _catalog()[label][0]


def run_files(paths: list[Path]) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 40)
    pd.set_option("display.min_rows", 16)
    con, errors = connect(), 0
    for path in paths:
        print(f"\n{'#' * 100}\n# {path.name}\n{'#' * 100}")
        for label, ttl, sql in parse_sql_file(path):
            t0 = time.perf_counter()
            try:
                df = pd.read_sql_query(sql, con)
                print(f"\n--- [{label}] {ttl}  ({len(df)} rows, {time.perf_counter() - t0:.2f}s)")
                print(df.to_string(index=False) if len(df) <= 40 else df)
            except Exception as exc:  # noqa: BLE001 - report every failing statement
                errors += 1
                print(f"\n--- [{label}] {ttl}  ERROR: {exc}")
    print(f"\nERRORS: {errors}")
    return errors


if __name__ == "__main__":
    files = [Path(p) for p in sys.argv[1:]] or sorted(SQL_DIR.glob("*.sql"))
    sys.exit(1 if run_files(files) else 0)
