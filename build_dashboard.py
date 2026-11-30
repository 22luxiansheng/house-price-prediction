"""Build the SQL-backed analytics dashboard.

Usage:
    python build_dashboard.py

Outputs:
    outputs/houses.db        -- SQLite database with the raw data
    outputs/queries.sql      -- the analytical SQL used
    outputs/dashboard.html   -- self-contained dashboard (double-click to open)
"""
from src.config import Config
from src.dashboard import build_dashboard
from src.db import QUERIES, build_database, dump_sql, load_analysis


def main() -> None:
    cfg = Config()
    cfg.ensure_dirs()

    db_path = build_database(cfg)
    print(f"[1/3] database  -> {db_path}")

    analysis = load_analysis(cfg, db_path)
    dump_sql(cfg)
    print(f"[2/3] SQL        -> {cfg.out_dir / 'queries.sql'}")

    out = build_dashboard(cfg, analysis, cfg.out_dir / "dashboard.html", QUERIES)
    print(f"[3/3] dashboard  -> {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
