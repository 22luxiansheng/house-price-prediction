"""End-to-end entry point.

Usage:
    python run.py                    # full run (5-fold CV + baselines)
    python run.py --epochs 60        # quicker experiment
    python run.py --no-baselines     # neural net only
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import Config
from src.data import feature_columns, load_data
from src.evaluate import compute_metrics, run_baselines
from src.train import cross_validate
from src.utils import get_logger, save_json, set_seed


def parse_args() -> Config:
    cfg = Config()
    parser = argparse.ArgumentParser(description="Ames house-price prediction")
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--folds", type=int, default=cfg.n_folds)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()
    cfg.epochs = args.epochs
    cfg.n_folds = args.folds
    cfg.seed = args.seed
    cfg.run_baselines = not args.no_baselines
    return cfg


def plot_loss_curve(history, path):
    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_loss"] for h in history], label="Train MSE (log)")
    plt.plot(epochs, [h["val_loss"] for h in history], label="Val MSE (log)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (log space)")
    plt.title("Training / validation loss (fold 1, early stopping)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_pred_vs_actual(y_true, y_pred, path):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=12, alpha=0.5)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="y = x")
    plt.xlabel("Actual SalePrice ($)")
    plt.ylabel("Predicted SalePrice ($)")
    plt.title("Out-of-fold predictions vs actual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    cfg.ensure_dirs()
    logger = get_logger()

    train, test = load_data(cfg)
    feats = feature_columns(cfg, train)
    y_dollar = train[cfg.target].to_numpy(dtype=np.float64)
    logger.info("train=%s  test=%s  features=%d  folds=%d",
                train.shape, test.shape, len(feats), cfg.n_folds)

    rows = []

    # ---- baselines ----------------------------------------------------
    if cfg.run_baselines:
        logger.info("Running traditional baselines ...")
        baselines = run_baselines(train, test, feats, cfg, logger)
        for name, res in baselines.items():
            rows.append({"Model": name, **res["metrics"]})

    # ---- neural network ----------------------------------------------
    logger.info("Training embedding MLP (%d-fold CV) ...", cfg.n_folds)
    oof_log, test_pred_log, history, _ = cross_validate(
        train, test, feats, cfg, logger
    )
    nn_metrics = compute_metrics(y_dollar, np.expm1(oof_log))
    rows.append({"Model": "EmbeddingMLP (ours)", **nn_metrics})

    # ---- results ------------------------------------------------------
    comparison = pd.DataFrame(rows).sort_values("RMSE($)").reset_index(drop=True)
    comparison.to_csv(cfg.out_dir / "comparison.csv", index=False)
    save_json(
        {"config": {k: v for k, v in cfg.__dict__.items()
                    if isinstance(v, (int, float, str, tuple))},
         "results": rows},
        cfg.out_dir / "metrics.json",
    )

    plot_loss_curve(history, cfg.figures_dir / "loss_curve.png")
    plot_pred_vs_actual(y_dollar, np.expm1(oof_log),
                        cfg.figures_dir / "pred_vs_actual.png")

    submission = pd.DataFrame({
        cfg.id_col: test[cfg.id_col],
        cfg.target: np.expm1(test_pred_log),
    })
    submission.to_csv(cfg.out_dir / "submission.csv", index=False)

    logger.info("\n%s", comparison.to_string(index=False))
    logger.info("Saved: comparison.csv, metrics.json, submission.csv, figures/")


if __name__ == "__main__":
    main()
