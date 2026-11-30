"""Project configuration.

All hyper-parameters and paths live here so experiments are reproducible
and easy to describe in a README / CV.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """Central experiment configuration."""

    # --- paths ---------------------------------------------------------
    data_dir: Path = ROOT / "data"
    out_dir: Path = ROOT / "outputs"
    train_file: str = "kaggle_house_pred_train.csv"
    test_file: str = "kaggle_house_pred_test.csv"

    # --- column names --------------------------------------------------
    id_col: str = "Id"
    target: str = "SalePrice"

    # --- cross validation ---------------------------------------------
    n_folds: int = 5
    seed: int = 42

    # --- neural network -------------------------------------------------
    hidden_dims: tuple = (256, 128, 64)
    dropout: float = 0.30
    emb_dropout: float = 0.10
    # sklearn-style embedding sizing: emb_dim = min(cap, (cardinality + 1) // 2)
    max_emb_dim: int = 50

    # --- optimisation ---------------------------------------------------
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 25          # early-stopping patience (epochs)
    lr_scheduler_step: int = 40
    lr_scheduler_gamma: float = 0.5

    # --- feature engineering -------------------------------------------
    skew_threshold: float = 0.75   # |skew| above this -> log1p transform
    missing_threshold: float = 0.01  # missing-rate above this -> add indicator

    # --- output ---------------------------------------------------------
    @property
    def figures_dir(self) -> Path:
        return self.out_dir / "figures"

    def ensure_dirs(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
