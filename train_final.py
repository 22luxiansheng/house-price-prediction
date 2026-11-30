"""Train one final model on all training data and save inference artifacts.

Run this once before starting the web app:
    python train_final.py

Produces in outputs/:
    preprocessor.pkl   -- fitted Preprocessor
    model.pt           -- model weights + metadata
    template.pkl       -- default feature values (median / mode)
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.config import Config
from src.data import ORDINAL_MAPS, Preprocessor, feature_columns, load_data
from src.model import EmbeddingMLP
from src.train import _fit_fold, _loader
from src.utils import get_logger, set_seed


def main() -> None:
    cfg = Config()
    cfg.ensure_dirs()
    set_seed(cfg.seed)
    log = get_logger("train_final")

    train, _ = load_data(cfg)
    feats = feature_columns(cfg, train)

    pre = Preprocessor(ORDINAL_MAPS, cfg.skew_threshold, cfg.missing_threshold)
    pre.fit(train[feats])
    xn, xc, cards = pre.transform(train[feats])
    y = np.log1p(train[cfg.target].to_numpy(dtype=np.float64))

    idx = np.arange(len(train))
    tr, va = train_test_split(idx, test_size=0.12, random_state=cfg.seed)
    mu, sd = float(y[tr].mean()), float(y[tr].std() or 1.0)

    device = torch.device("cpu")
    train_loader = _loader(xn[tr], xc[tr], (y[tr] - mu) / sd, cfg.batch_size, True)
    val_loader = _loader(xn[va], xc[va], (y[va] - mu) / sd, cfg.batch_size, False)

    model = EmbeddingMLP(xn.shape[1], cards, cfg).to(device)
    model, history, best_val = _fit_fold(model, train_loader, val_loader, cfg, device)
    log.info("final model trained | best val MSE(scaled)=%.5f | epochs=%d",
             best_val, len(history))

    with open(cfg.out_dir / "preprocessor.pkl", "wb") as f:
        pickle.dump(pre, f)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_numeric": int(xn.shape[1]),
            "cardinalities": cards,
            "config": {
                "hidden_dims": cfg.hidden_dims,
                "dropout": cfg.dropout,
                "emb_dropout": cfg.emb_dropout,
                "max_emb_dim": cfg.max_emb_dim,
            },
            "mu": mu,
            "sd": sd,
        },
        cfg.out_dir / "model.pt",
    )

    template = {}
    for c in feats:
        col = train[c]
        if pd.api.types.is_numeric_dtype(col):
            template[c] = col.median()
        else:
            mode = col.mode()
            template[c] = mode.iloc[0] if not mode.empty else "MISSING"
    pd.DataFrame([template]).to_pickle(cfg.out_dir / "template.pkl")

    log.info("saved preprocessor.pkl, model.pt, template.pkl -> %s", cfg.out_dir)


if __name__ == "__main__":
    main()
