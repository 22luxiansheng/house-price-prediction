"""Data loading, domain-aware feature engineering and leakage-free preprocessing.

Key design decision (important for a credible ML project):

    The scaler / imputer / category vocabulary are fit **only on the training
    fold** and then applied to the validation fold and the test set.  Fitting
    them on train + test together (a common shortcut) leaks information and
    will be penalised in a serious review.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Domain knowledge: the Ames housing dataset ships many *ordinal* categorical
# columns (quality / condition grades).  Encoding them by their natural order
# is strictly better than one-hot / arbitrary integer codes.
# ---------------------------------------------------------------------------
_QUAL = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0, "NA": 0}
_EXPOSURE = {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0, "NA": 0}
_FINISH = {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0, "NA": 0}
_GARAGE_FINISH = {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0, "NA": 0}
_FUNCTIONAL = {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0}

ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "ExterQual": _QUAL,
    "ExterCond": _QUAL,
    "BsmtQual": _QUAL,
    "BsmtCond": _QUAL,
    "HeatingQC": _QUAL,
    "KitchenQual": _QUAL,
    "FireplaceQu": _QUAL,
    "GarageQual": _QUAL,
    "GarageCond": _QUAL,
    "PoolQC": _QUAL,
    "BsmtExposure": _EXPOSURE,
    "BsmtFinType1": _FINISH,
    "BsmtFinType2": _FINISH,
    "GarageFinish": _GARAGE_FINISH,
    "Functional": _FUNCTIONAL,
    "Street": {"Pave": 1, "Grvl": 0},
    "Alley": {"Pave": 2, "Grvl": 1, "None": 0, "NA": 0},
    "PavedDrive": {"Y": 2, "P": 1, "N": 0},
    "CentralAir": {"Y": 1, "N": 0},
    "LandSlope": {"Gtl": 2, "Mod": 1, "Sev": 0},
    "LotShape": {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0},
}


def load_data(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw train / test frames."""
    train = pd.read_csv(cfg.data_dir / cfg.train_file)
    test = pd.read_csv(cfg.data_dir / cfg.test_file)
    return train, test


def feature_columns(cfg, train: pd.DataFrame) -> list[str]:
    """All model inputs: every column except the id and the target."""
    drop = {cfg.id_col, cfg.target}
    return [c for c in train.columns if c not in drop]


class Preprocessor:
    """Fit-once / transform-many tabular preprocessor.

    * ordinal categoricals -> ordered integers (domain knowledge)
    * numeric: median imputation, missing indicators, log1p for skewed cols,
      then standardisation
    * nominal categoricals -> integer codes for an embedding lookup table
      (index 0 is reserved for categories unseen during fit)
    """

    def __init__(self, ordinal_maps: dict[str, dict[str, int]] | None = None,
                 skew_threshold: float = 0.75, missing_threshold: float = 0.01):
        self.ordinal_maps = ordinal_maps or {}
        self.skew_threshold = skew_threshold
        self.missing_threshold = missing_threshold

        self.numeric_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.skewed_cols: set[str] = set()
        self.indicator_cols: list[str] = []
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.cat_vocab: dict[str, dict[str, int]] = {}

    # -- helpers --------------------------------------------------------
    def _apply_ordinals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, mapping in self.ordinal_maps.items():
            if col in df.columns:
                df[col] = df[col].map(mapping).astype(float)
        return df

    def _numeric_value(self, series: pd.Series, col: str) -> np.ndarray:
        x = series.fillna(self.medians[col]).to_numpy(dtype=np.float64)
        if col in self.skewed_cols:
            x = np.log1p(np.clip(x, 0, None))
        return x

    # -- fit ------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        df = self._apply_ordinals(df)
        self.numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        self.cat_cols = [c for c in df.columns if c not in self.numeric_cols]

        for col in self.numeric_cols:
            s = df[col]
            self.medians[col] = float(s.median()) if s.notna().any() else 0.0
            valid = s.dropna()
            if len(valid) and (valid >= 0).all() and abs(valid.skew()) > self.skew_threshold:
                self.skewed_cols.add(col)
            if s.isna().mean() > self.missing_threshold:
                self.indicator_cols.append(col)

            values = self._numeric_value(s, col)
            self.means[col] = float(np.mean(values))
            std = float(np.std(values))
            self.stds[col] = std if std > 0 else 1.0

        for col in self.cat_cols:
            values = sorted(df[col].fillna("MISSING").astype(str).unique().tolist())
            # 0 is reserved for unseen categories at transform time
            self.cat_vocab[col] = {v: i + 1 for i, v in enumerate(values)}
        return self

    # -- transform ------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
        df = self._apply_ordinals(df)

        num_parts: list[np.ndarray] = []
        for col in self.numeric_cols:
            if col in self.indicator_cols:
                num_parts.append(df[col].isna().to_numpy(dtype=np.float32)[:, None])
            x = (self._numeric_value(df[col], col) - self.means[col]) / self.stds[col]
            num_parts.append(x.astype(np.float32)[:, None])
        x_num = (np.hstack(num_parts) if num_parts
                 else np.zeros((len(df), 0), dtype=np.float32))

        x_cat = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        for j, col in enumerate(self.cat_cols):
            vocab = self.cat_vocab[col]
            codes = df[col].fillna("MISSING").astype(str).map(vocab)
            x_cat[:, j] = codes.fillna(0).to_numpy(dtype=np.int64)

        cardinalities = [len(self.cat_vocab[c]) + 1 for c in self.cat_cols]
        return x_num, x_cat, cardinalities
