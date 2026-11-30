# Ames House Price Prediction with Entity Embeddings

A leakage-free, reproducible deep-learning pipeline for the
[Ames Housing](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
price-prediction task. The model combines **entity embeddings** for categorical
features with an MLP, and is benchmarked honestly against three traditional
baselines on identical cross-validation folds.

## Highlights

- **Entity embeddings** for ~40 categorical columns (Guo & Berkhahn, 2016) —
  dense learned representations instead of naive one-hot + MLP.
- **No data leakage**: imputation, scaling, skew correction and category
  vocabularies are fit **inside each CV fold on the training split only**.
- **Honest baselines**: Ridge, Random Forest and Histogram Gradient Boosting
  evaluated on the same folds and the same leakage-free protocol.
- **Competition metrics**: RMSE (USD), RMSLE and R² — the metrics that matter
  on Kaggle, not just raw MSE.
- **SQL analytics + dashboard**: the raw data is loaded into SQLite, every
  dashboard chart is backed by a documented SQL query, and a self-contained
  interactive HTML dashboard is generated (`outputs/dashboard.html`).
- **Web app (Streamlit)**: an interactive site to predict a house price from
  its features, keep a history of predictions, and browse the dashboard.
- **Early stopping**, fixed seeds and run logging for reproducibility.

## Results

_5-fold cross-validation, out-of-fold metrics in dollar space._

| Model | RMSE ($) | RMSLE | MAE ($) | R² |
|---|---|---|---|---|
| HistGradientBoosting | 30,839 | 0.1369 | 16,823 | 0.849 |
| RandomForest | 31,926 | 0.1469 | 17,858 | 0.838 |
| **EmbeddingMLP (ours)** | 39,596 | 0.1402 | 16,895 | 0.751 |
| Ridge | 83,205 | 0.1536 | 17,591 | -0.098 |

On **RMSLE** — the metric used by the Kaggle competition — the embedding MLP
(0.1402) ranks **2nd**, ahead of Random Forest (0.1469) and close to the tuned
gradient-boosting baseline (0.1369). Tree ensembles are strong on this small
tabular dataset; the neural model stays competitive while using a fundamentally
different (embedding-based) representation.

## Project structure

```
house_price_dl/
├── run.py              # baselines + NN training, writes results & figures
├── build_dashboard.py  # SQLite + SQL analysis -> static HTML dashboard
├── train_final.py      # train final model, save inference artifacts
├── app.py              # Streamlit web app: predict / history / dashboard
├── run.bat / build_dashboard.bat / start_app.bat   # double-click launchers
├── requirements.txt
├── data/               # train / test CSVs
├── src/
│   ├── config.py       # all hyper-parameters in one place
│   ├── data.py         # feature engineering + leakage-free Preprocessor
│   ├── model.py        # EmbeddingMLP (embeddings + BatchNorm + MLP)
│   ├── train.py        # K-fold training with target standardisation & early stop
│   ├── evaluate.py     # metrics + traditional baselines
│   ├── db.py           # SQLite loader + analytical SQL queries
│   ├── dashboard.py    # Plotly figures + self-contained HTML dashboard
│   ├── predictor.py    # loads saved model, predicts from user fields
│   ├── history.py      # prediction history in SQLite
│   └── utils.py        # seeding, logging, io
└── outputs/            # generated: comparison.csv, metrics.json, submission.csv,
                        # houses.db, queries.sql, dashboard.html, model.pt,
                        # preprocessor.pkl, template.pkl, predictions.db, figures/
```

## How to run

```bash
# 1. install dependencies (Tsinghua mirror for users in China)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. full run: 5-fold CV + baselines + submission
python run.py

# useful variants
python run.py --epochs 80 --folds 3   # quicker experiment
python run.py --no-baselines          # neural network only

# 3. build the SQL-backed analytics dashboard
python build_dashboard.py             # -> outputs/dashboard.html

# 4. train the final model used by the web app
python train_final.py                 # -> outputs/model.pt, preprocessor.pkl, template.pkl

# 5. launch the web app (opens in your browser at http://localhost:8501)
streamlit run app.py
```

All outputs are written to `outputs/`:

| file | content |
|---|---|
| `comparison.csv` | model vs baseline metrics |
| `metrics.json` | full metrics + config snapshot |
| `submission.csv` | Kaggle-format predictions |
| `figures/loss_curve.png` | train/val loss with early stopping |
| `figures/pred_vs_actual.png` | out-of-fold predictions vs truth |
| `houses.db` | SQLite database of the raw data |
| `queries.sql` | the analytical SQL used by the dashboard |
| `dashboard.html` | self-contained interactive dashboard (double-click to open) |
| `model.pt`, `preprocessor.pkl`, `template.pkl` | inference artifacts for the web app |
| `predictions.db` | prediction history saved by the web app |

## SQL analytics & dashboard

`src/db.py` loads both CSVs into a local **SQLite** database and expresses every
analytical view as SQL (aggregations by neighbourhood, quality and year sold,
missing-value profiling, generated `CASE`-based null counts, ...).  The queries
are written to `outputs/queries.sql` so they can be inspected and reused.

`src/dashboard.py` renders those results with **Plotly** into a single,
self-contained `outputs/dashboard.html` — plotly.js is embedded, so the file
opens offline with a double-click and can be shared as-is.  Each chart card
also exposes the SQL that produced it.

Charts: price distribution, average price by neighbourhood / quality / year
sold, living-area vs price, top price correlations, missing-value profile, and
a model-vs-baseline comparison.

## Web app

`app.py` is a **Streamlit** app with three tabs:

- **Predict** — enter house features (neighbourhood, overall quality, living
  area, year built, bedrooms, bathrooms, garage, basement) and get a price
  prediction from the trained network; every prediction is stored.
- **History** — browse saved predictions, export them to CSV, or clear them.
- **Dashboard** — the SQL-backed Plotly charts rendered interactively.

Run it with `streamlit run app.py` (or double-click `start_app.bat`); it opens
at http://localhost:8501.

## Method

**Feature engineering (`src/data.py`)**
- Ordinal quality/condition columns encoded by their natural order (domain
  knowledge of the Ames schema), not arbitrary codes.
- Numeric columns: median imputation, missing-value indicators for sparse
  columns, `log1p` correction for skewed distributions, then standardisation.
- Nominal categoricals: integer codes fed to embedding tables; index 0 is
  reserved for unseen categories.

**Model (`src/model.py`)**
- One embedding table per categorical column, dimension `min(50, (card+1)//2)`.
- Concatenated with the (batch-normalised) numeric block, then
  `256 → 128 → 64` MLP with BatchNorm, ReLU and dropout.

**Training (`src/train.py`)**
- Target is log-transformed and standardised using training-fold statistics.
- Adam + weight decay, StepLR schedule, early stopping on validation MSE.
- Test predictions are averaged over the K folds.

## Notes

This project is built for clarity and correctness over raw leaderboard score;
the point is a defensible methodology, a fair comparison, and reproducible
numbers.
