"""SQL layer.

The raw CSVs are loaded into a local SQLite database, and every analytical
question the dashboard answers is expressed as SQL.  This keeps the analysis
reproducible and shows the data-engineering side of the project.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .config import Config

TRAIN = "train"
TEST = "test"


def build_database(cfg: Config, db_path: Path | None = None) -> Path:
    """Load the raw CSVs into an indexed SQLite database."""
    db_path = Path(db_path) if db_path else cfg.out_dir / "houses.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(cfg.data_dir / cfg.train_file)
    test = pd.read_csv(cfg.data_dir / cfg.test_file)

    with sqlite3.connect(db_path) as conn:
        train.to_sql(TRAIN, conn, if_exists="replace", index=False)
        test.to_sql(TEST, conn, if_exists="replace", index=False)
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_neigh ON {TRAIN}(Neighborhood)")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_qual ON {TRAIN}(OverallQual)")
        conn.commit()
    return db_path


def query(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn)


# ---------------------------------------------------------------------------
# Analytical SQL used by the dashboard.  Kept as text so it can be displayed
# next to each chart (and written to outputs/queries.sql).
# ---------------------------------------------------------------------------
QUERIES: dict[str, str] = {
    "summary": f"""
        SELECT COUNT(*)                     AS houses,
               ROUND(AVG(SalePrice), 0)     AS avg_price,
               ROUND(MIN(SalePrice), 0)     AS min_price,
               ROUND(MAX(SalePrice), 0)     AS max_price,
               ROUND(AVG(GrLivArea), 0)     AS avg_living_area
        FROM {TRAIN}
    """,
    "price_hist": f'SELECT SalePrice FROM {TRAIN}',
    "price_by_neighborhood": f"""
        SELECT Neighborhood,
               COUNT(*)                 AS n,
               ROUND(AVG(SalePrice), 0) AS avg_price
        FROM {TRAIN}
        GROUP BY Neighborhood
        ORDER BY avg_price DESC
    """,
    "price_by_quality": f"""
        SELECT OverallQual              AS quality,
               COUNT(*)                 AS n,
               ROUND(AVG(SalePrice), 0) AS avg_price
        FROM {TRAIN}
        GROUP BY OverallQual
        ORDER BY OverallQual
    """,
    "price_by_year": f"""
        SELECT CAST(YrSold AS INTEGER)  AS year,
               COUNT(*)                 AS n,
               ROUND(AVG(SalePrice), 0) AS avg_price
        FROM {TRAIN}
        GROUP BY YrSold
        ORDER BY year
    """,
    "scatter_living": f"""
        SELECT GrLivArea AS living_area, SalePrice, OverallQual AS quality
        FROM {TRAIN}
    """,
}


def _missing_sql(columns: list[str]) -> str:
    parts = [f'SUM(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) AS "{c}"' for c in columns]
    return "SELECT " + ", ".join(parts) + f" FROM {TRAIN}"


def load_analysis(cfg: Config, db_path: Path | None = None) -> dict:
    """Run all analytical queries and return a dict of DataFrames."""
    db_path = Path(db_path) if db_path else cfg.out_dir / "houses.db"

    with sqlite3.connect(db_path) as conn:
        out = {name: query(conn, sql) for name, sql in QUERIES.items()}

        # feature/price correlation (pulled via SQL, correlated in pandas)
        train = query(conn, f"SELECT * FROM {TRAIN}")
        numeric = train.select_dtypes("number")
        corr = numeric.corr()["SalePrice"].drop("SalePrice")
        corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
        out["corr"] = corr.reset_index()
        out["corr"].columns = ["feature", "corr"]

        # per-column missing counts — generated SQL (one CASE per column)
        cols = list(train.columns)
        missing = query(conn, _missing_sql(cols)).T.iloc[:, 0]
        missing = missing.sort_values(ascending=False)
        out["missing"] = missing.reset_index()
        out["missing"].columns = ["column", "missing"]
        out["missing"]["pct"] = out["missing"]["missing"] / len(train) * 100
        out["n_rows"] = len(train)

    return out


def dump_sql(cfg: Config, path: Path | None = None) -> None:
    """Write the SQL used by the dashboard to a readable file."""
    path = Path(path) if path else cfg.out_dir / "queries.sql"
    lines = ["-- Analytical SQL used by the dashboard.\n"]
    for name, sql in QUERIES.items():
        lines.append(f"-- {name}\n{sql.strip()};\n")
    path.write_text("\n".join(lines), encoding="utf-8")
