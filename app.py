"""Streamlit web app: predict a house price, view prediction history and dashboard.

Run:
    streamlit run app.py        (or double-click start_app.bat)
"""
from __future__ import annotations

import datetime

import pandas as pd
import streamlit as st

import src.history as history
from src.config import Config
from src.dashboard import build_figures
from src.db import QUERIES, build_database, load_analysis
from src.predictor import Predictor

cfg = Config()
cfg.ensure_dirs()
PRED_DB = cfg.out_dir / "predictions.db"

st.set_page_config(page_title="房价预测", page_icon="🏠", layout="wide")


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor(cfg.out_dir)


@st.cache_data
def get_analysis() -> dict:
    db = build_database(cfg)
    return load_analysis(cfg, db)


@st.cache_data
def get_neighborhoods() -> list[str]:
    train = pd.read_csv(cfg.data_dir / cfg.train_file, usecols=["Neighborhood"])
    return sorted(train["Neighborhood"].dropna().unique().tolist())


history.init_db(PRED_DB)

st.title("🏠 房价预测 · 数据分析平台")
st.caption("Ames Housing · 实体嵌入神经网络 · SQL 分析看板")

model_ready = (cfg.out_dir / "model.pt").exists()
if not model_ready:
    st.error(
        "尚未生成模型。请先在项目目录运行一次：\n\n"
        "```\n.venv\\Scripts\\python.exe train_final.py\n```"
    )

tab_predict, tab_history, tab_dash = st.tabs(["🔮 预测房价", "📋 预测记录", "📊 可视化看板"])

# ---------------------------------------------------------------------------
# Tab 1 — prediction
# ---------------------------------------------------------------------------
with tab_predict:
    neighborhoods = get_neighborhoods()
    default_idx = neighborhoods.index("CollgCr") if "CollgCr" in neighborhoods else 0

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            neighborhood = st.selectbox("社区 Neighborhood", neighborhoods, index=default_idx)
            overall_qual = st.slider("整体质量 OverallQual (1–10)", 1, 10, 6)
            gr_liv_area = st.number_input("居住面积 GrLivArea (sqft)", 300, 6000, 1500, step=50)
            year_built = st.number_input("建造年份 YearBuilt", 1870, 2010, 1975, step=1)
        with c2:
            bedrooms = st.slider("卧室数 BedroomAbvGr", 0, 8, 3)
            full_bath = st.slider("全卫数 FullBath", 0, 4, 2)
            garage_cars = st.slider("车库车位数 GarageCars", 0, 4, 2)
            total_bsmt = st.number_input("地下室面积 TotalBsmtSF (sqft)", 0, 5000, 1000, step=50)

        submitted = st.form_submit_button("🔮 预测价格", width="stretch")

    if submitted:
        if not model_ready:
            st.error("模型未就绪，请先运行 train_final.py。")
        else:
            updates = {
                "Neighborhood": neighborhood,
                "OverallQual": overall_qual,
                "GrLivArea": gr_liv_area,
                "YearBuilt": year_built,
                "BedroomAbvGr": bedrooms,
                "FullBath": full_bath,
                "GarageCars": garage_cars,
                "TotalBsmtSF": total_bsmt,
            }
            price, _ = get_predictor().predict_with_row(updates)
            st.metric("预测售价 Predicted SalePrice", f"${price:,.0f}")
            history.add_record(PRED_DB, {
                "ts": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "neighborhood": neighborhood,
                "overall_qual": overall_qual,
                "gr_liv_area": gr_liv_area,
                "year_built": year_built,
                "bedrooms": bedrooms,
                "full_bath": full_bath,
                "garage_cars": garage_cars,
                "total_bsmt_sf": total_bsmt,
                "predicted_price": round(price, 2),
            })
            st.success("已保存到「预测记录」")

# ---------------------------------------------------------------------------
# Tab 2 — history
# ---------------------------------------------------------------------------
with tab_history:
    records = history.get_records(PRED_DB)
    if records.empty:
        st.info("还没有预测记录。去「预测房价」页面试一下吧。")
    else:
        st.write(f"共 {len(records)} 条预测记录")
        display = records.drop(columns=["id"]).rename(columns={
            "ts": "时间", "neighborhood": "社区", "overall_qual": "质量",
            "gr_liv_area": "面积", "year_built": "年份", "bedrooms": "卧室",
            "full_bath": "全卫", "garage_cars": "车位", "total_bsmt_sf": "地下室",
            "predicted_price": "预测价($)",
        })
        st.dataframe(display, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ 导出 CSV",
            records.to_csv(index=False).encode("utf-8-sig"),
            "predictions.csv",
            "text/csv",
        )
        if st.button("🗑️ 清空记录"):
            history.clear(PRED_DB)
            st.rerun()

# ---------------------------------------------------------------------------
# Tab 3 — dashboard
# ---------------------------------------------------------------------------
with tab_dash:
    analysis = get_analysis()
    summary = analysis["summary"].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("房屋数", f"{int(summary['houses']):,}")
    k2.metric("平均房价", f"${summary['avg_price']:,.0f}")
    k3.metric("最低价", f"${summary['min_price']:,.0f}")
    k4.metric("最高价", f"${summary['max_price']:,.0f}")

    figs = build_figures(analysis, cfg, QUERIES)
    cols = st.columns(2)
    for i, item in enumerate(figs):
        with cols[i % 2]:
            st.subheader(item["title"])
            st.plotly_chart(item["fig"], width="stretch")
            if item.get("sql"):
                with st.expander("查看 SQL"):
                    st.code(item["sql"].strip(), language="sql")
