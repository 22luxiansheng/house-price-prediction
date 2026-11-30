"""Prediction history stored in a small SQLite database."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

_COLUMNS = [
    "ts", "neighborhood", "overall_qual", "gr_liv_area",
    "year_built", "bedrooms", "full_bath", "garage_cars",
    "total_bsmt_sf", "predicted_price",
]


def _connect(path: Path | str) -> sqlite3.Connection:
    return sqlite3.connect(path)


def init_db(path: Path | str) -> None:
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                ts            TEXT,
                neighborhood  TEXT,
                overall_qual  INTEGER,
                gr_liv_area   REAL,
                year_built    INTEGER,
                bedrooms      INTEGER,
                full_bath     INTEGER,
                garage_cars   REAL,
                total_bsmt_sf REAL,
                predicted_price REAL
            )
            """
        )
        conn.commit()


def add_record(path: Path | str, record: dict) -> None:
    cols = ", ".join(_COLUMNS)
    placeholders = ", ".join(["?"] * len(_COLUMNS))
    values = tuple(record.get(c) for c in _COLUMNS)
    with _connect(path) as conn:
        conn.execute(f"INSERT INTO predictions ({cols}) VALUES ({placeholders})", values)
        conn.commit()


def get_records(path: Path | str) -> pd.DataFrame:
    with _connect(path) as conn:
        try:
            return pd.read_sql_query(
                "SELECT * FROM predictions ORDER BY id DESC", conn
            )
        except Exception:
            return pd.DataFrame(columns=["id"] + _COLUMNS)


def clear(path: Path | str) -> None:
    with _connect(path) as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()
