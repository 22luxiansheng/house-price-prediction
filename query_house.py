"""Search house prices in the SQLite database.

Examples:
    python query_house.py --id 100
    python query_house.py --id 1500            # test set -> predicted price
    python query_house.py --neighborhood CollgCr
    python query_house.py --neighborhood CollgCr --min-area 2000 --bedrooms 3
    python query_house.py --max-price 150000 --bedrooms 4
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

# make Chinese output display correctly in the Windows console
if sys.platform == "win32":
    os.system("chcp 65001 >nul")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
DB = ROOT / "outputs" / "houses.db"
SUBMISSION = ROOT / "outputs" / "submission.csv"

KEY_COLS = [
    "Id", "Neighborhood", "OverallQual", "GrLivArea",
    "YearBuilt", "BedroomAbvGr", "FullBath", "GarageCars",
]


def _print_house(row: pd.Series) -> None:
    for col in KEY_COLS:
        print(f"  {col:<14}: {row[col]}")


def search_by_id(conn: sqlite3.Connection, house_id: int) -> None:
    cols = ", ".join(f'"{c}"' for c in KEY_COLS)
    train = pd.read_sql_query(
        f'SELECT {cols}, "SalePrice" FROM train WHERE Id = ?', conn, params=(house_id,)
    )
    if len(train):
        row = train.iloc[0]
        print(f"找到房屋 Id={house_id}（训练集，含真实成交价）")
        _print_house(row)
        print(f"  SalePrice     : ${row['SalePrice']:,.0f}")
        return

    test = pd.read_sql_query(
        f'SELECT {cols} FROM test WHERE Id = ?', conn, params=(house_id,)
    )
    if len(test):
        row = test.iloc[0]
        print(f"找到房屋 Id={house_id}（测试集，无真实价格）")
        _print_house(row)
        if SUBMISSION.exists():
            sub = pd.read_csv(SUBMISSION)
            match = sub[sub["Id"] == house_id]
            if len(match):
                print(f"  预测售价      : ${match['SalePrice'].iloc[0]:,.0f}")
        else:
            print("  (尚无预测，先运行 run.py 生成 submission.csv)")
        return

    print(f"没找到 Id={house_id}。训练集 Id 为 1–1460，测试集为 1461 起。")


def search_by_filters(conn, neighborhood, min_area, max_price, bedrooms) -> None:
    where, params = [], []
    if neighborhood:
        where.append("Neighborhood = ?")
        params.append(neighborhood)
    if min_area is not None:
        where.append("GrLivArea >= ?")
        params.append(min_area)
    if max_price is not None:
        where.append("SalePrice <= ?")
        params.append(max_price)
    if bedrooms is not None:
        where.append("BedroomAbvGr >= ?")
        params.append(bedrooms)

    clause = ("WHERE " + " AND ".join(where)) if where else ""
    cols = ", ".join(f'"{c}"' for c in KEY_COLS)
    df = pd.read_sql_query(
        f'SELECT {cols}, "SalePrice" FROM train {clause}', conn, params=params
    )
    if df.empty:
        print("没有符合条件。")
        return

    p = df["SalePrice"]
    print(f"共 {len(df)} 套符合条件的房屋")
    print(
        f"均价 ${p.mean():,.0f} | 中位 ${p.median():,.0f} | "
        f"最低 ${p.min():,.0f} | 最高 ${p.max():,.0f}"
    )
    print("\n价格最高的 10 套：")
    print(df.sort_values("SalePrice", ascending=False).head(10).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Search house prices in houses.db")
    ap.add_argument("--id", type=int, help="按房屋 Id 精确查询")
    ap.add_argument("--neighborhood", help="按社区筛选，如 CollgCr / NoRidge")
    ap.add_argument("--min-area", type=float, help="最小居住面积 GrLivArea")
    ap.add_argument("--max-price", type=float, help="最高价格（仅训练集有价）")
    ap.add_argument("--bedrooms", type=int, help="至少几间卧室")
    args = ap.parse_args()

    if not DB.exists():
        print("找不到数据库，请先运行: python build_dashboard.py")
        return

    with sqlite3.connect(DB) as conn:
        if args.id is not None:
            search_by_id(conn, args.id)
        else:
            search_by_filters(conn, args.neighborhood, args.min_area,
                              args.max_price, args.bedrooms)


if __name__ == "__main__":
    main()
