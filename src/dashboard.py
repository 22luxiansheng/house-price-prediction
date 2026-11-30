"""Build dashboard figures and a self-contained HTML dashboard.

`build_figures` returns reusable (title, figure, sql) dicts that are shared by
the static HTML dashboard and the Streamlit app.
"""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .config import Config

ACCENT = "#2b6cb0"
ACCENT2 = "#dd6b20"
GRID = "#e2e8f0"

_BASE_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=10, r=10, t=10, b=10),
    font=dict(family="Segoe UI, Arial", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(bgcolor="white"),
)


def _fig(traces, height=340, **layout):
    fig = go.Figure(data=traces)
    fig.update_layout(height=height, **_BASE_LAYOUT, **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _model_fig(cfg: Config):
    path = cfg.out_dir / "comparison.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).sort_values("RMSE($)").iloc[::-1]
    fig = _fig(
        [go.Bar(
            x=df["RMSE($)"],
            y=df["Model"],
            orientation="h",
            marker_color=[ACCENT2 if "ours" in m else ACCENT for m in df["Model"]],
            customdata=df["RMSLE"],
            hovertemplate="RMSE $%{x:,.0f}<br>RMSLE %{customdata:.4f}<extra></extra>",
        )],
        height=300,
    )
    fig.update_xaxes(title="RMSE ($)")
    return fig


def build_figures(analysis: dict, cfg: Config, queries: dict | None = None) -> list[dict]:
    """Return a list of {title, fig, sql} for every dashboard chart."""
    q = queries or {}
    figs: list[dict] = []

    def add(title, fig, sql=None):
        figs.append({"title": title, "fig": fig, "sql": sql})

    # 1. price distribution
    hist = analysis["price_hist"]["SalePrice"]
    fig = _fig([go.Histogram(x=hist, nbinsx=50, marker_color=ACCENT)], height=340)
    fig.update_xaxes(title="SalePrice ($)")
    fig.update_yaxes(title="count")
    add("Sale price distribution", fig, q.get("price_hist"))

    # 2. neighbourhood
    nb = analysis["price_by_neighborhood"].head(20)
    fig = _fig(
        [go.Bar(x=nb["avg_price"], y=nb["Neighborhood"], orientation="h",
                marker_color=ACCENT, customdata=nb["n"],
                hovertemplate="$%{x:,.0f}<br>n=%{customdata}<extra></extra>")],
        height=460,
    )
    fig.update_xaxes(title="Average SalePrice ($)")
    add("Average price by neighbourhood (top 20)", fig,
        q.get("price_by_neighborhood"))

    # 3. overall quality
    qual = analysis["price_by_quality"]
    fig = _fig(
        [go.Bar(x=qual["quality"], y=qual["avg_price"], marker_color=ACCENT,
                customdata=qual["n"],
                hovertemplate="$%{y:,.0f}<br>n=%{customdata}<extra></extra>")],
    )
    fig.update_xaxes(title="OverallQual (1–10)")
    fig.update_yaxes(title="Average SalePrice ($)")
    add("Average price by overall quality", fig, q.get("price_by_quality"))

    # 4. price by year sold
    yb = analysis["price_by_year"]
    fig = _fig(
        [go.Scatter(x=yb["year"], y=yb["avg_price"], mode="lines+markers",
                    line=dict(color=ACCENT2, width=3), marker=dict(size=8))],
    )
    fig.update_xaxes(title="Year sold")
    fig.update_yaxes(title="Average SalePrice ($)")
    add("Average price by year sold", fig, q.get("price_by_year"))

    # 5. living area vs price
    sc = analysis["scatter_living"]
    fig = _fig(
        [go.Scatter(
            x=sc["living_area"], y=sc["SalePrice"], mode="markers",
            marker=dict(color=sc["quality"], colorscale="Blues", size=6,
                        showscale=True, colorbar=dict(title="Qual")),
            hovertemplate="%{x:,.0f} sqft<br>$%{y:,.0f}<extra></extra>",
        )],
        height=400,
    )
    fig.update_xaxes(title="Above-ground living area (sqft)")
    fig.update_yaxes(title="SalePrice ($)")
    add("Living area vs price (colored by quality)", fig, q.get("scatter_living"))

    # 6. correlations
    corr = analysis["corr"].head(12).iloc[::-1]
    fig = _fig(
        [go.Bar(x=corr["corr"], y=corr["feature"], orientation="h",
                marker_color=[ACCENT if v >= 0 else ACCENT2 for v in corr["corr"]],
                hovertemplate="r = %{x:.3f}<extra></extra>")],
        height=380,
    )
    fig.update_xaxes(title="Pearson correlation with SalePrice")
    add("Top features correlated with price", fig)

    # 7. missing values
    miss = analysis["missing"].head(15).iloc[::-1]
    fig = _fig(
        [go.Bar(x=miss["pct"], y=miss["column"], orientation="h",
                marker_color=ACCENT, customdata=miss["missing"],
                hovertemplate="%{x:.1f}% missing<br>(%{customdata} rows)<extra></extra>")],
        height=420,
    )
    fig.update_xaxes(title="Missing (%)")
    add("Missing values by column (top 15)", fig)

    # 8. model comparison
    model_fig = _model_fig(cfg)
    if model_fig is not None:
        add("Model comparison — RMSE on 5-fold CV (our model in orange)", model_fig)

    return figs


# ---------------------------------------------------------------------------
# Static, self-contained HTML dashboard
# ---------------------------------------------------------------------------
def _card(title, fig, sql=None):
    body = fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displayModeBar": False, "responsive": True})
    det = ""
    if sql:
        det = f'<details><summary>View SQL</summary><pre>{html.escape(sql.strip())}</pre></details>'
    return f'<div class="card"><h3>{html.escape(title)}</h3>{body}{det}</div>'


def _kpi(label, value):
    return f'<div class="kpi"><span class="kpi-value">{value}</span><span class="kpi-label">{label}</span></div>'


def build_dashboard(cfg: Config, analysis: dict, out_path: Path | None = None,
                    queries: dict | None = None) -> Path:
    out_path = Path(out_path) if out_path else cfg.out_dir / "dashboard.html"
    figs = build_figures(analysis, cfg, queries)
    cards = [_card(f["title"], f["fig"], f["sql"]) for f in figs]

    summary = analysis["summary"].iloc[0]
    kpis = "".join([
        _kpi("houses", f"{int(summary['houses']):,}"),
        _kpi("average price", f"${summary['avg_price']:,.0f}"),
        _kpi("min price", f"${summary['min_price']:,.0f}"),
        _kpi("max price", f"${summary['max_price']:,.0f}"),
        _kpi("avg living area", f"{summary['avg_living_area']:,.0f} sqft"),
    ])

    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ames House Price — Analytics Dashboard</title>
<script>{get_plotlyjs()}</script>
<style>
  :root {{ --bg:#f7fafc; --card:#ffffff; --ink:#1a202c; --muted:#718096; --line:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:'Segoe UI',Arial,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:linear-gradient(120deg,#2b6cb0,#2c5282); color:#fff; padding:34px 40px; }}
  header h1 {{ margin:0 0 6px; font-size:26px; }}
  header p {{ margin:0; opacity:.85; }}
  .kpis {{ display:grid; grid-template-columns:repeat(5,1fr); gap:16px; padding:24px 40px 0; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; box-shadow:0 1px 3px rgba(0,0,0,.05); }}
  .kpi-value {{ display:block; font-size:24px; font-weight:700; color:#2c5282; }}
  .kpi-label {{ display:block; font-size:13px; color:var(--muted); margin-top:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:20px; padding:24px 40px 48px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 18px; box-shadow:0 1px 3px rgba(0,0,0,.05); }}
  .card h3 {{ margin:4px 6px 10px; font-size:15px; font-weight:600; }}
  details {{ margin:6px; }}
  summary {{ cursor:pointer; color:#2b6cb0; font-size:12px; }}
  pre {{ background:#2d3748; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; font-size:12px; line-height:1.5; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; padding:0 0 40px; }}
  @media (max-width:1100px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} .grid {{ grid-template-columns:1fr; }} }}
</style></head>
<body>
<header>
  <h1>Ames House Price — Analytics Dashboard</h1>
  <p>SQL-backed analysis · {int(analysis['n_rows']):,} training houses · generated by house_price_dl</p>
</header>
<div class="kpis">{kpis}</div>
<div class="grid">{''.join(cards)}</div>
<footer>Data: Kaggle Ames Housing · Built with SQLite + Plotly · self-contained HTML</footer>
</body></html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(document, encoding="utf-8")
    return out_path
