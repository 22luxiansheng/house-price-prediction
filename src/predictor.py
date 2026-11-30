"""Load saved artifacts and predict a house price from user-provided fields."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config
from .model import EmbeddingMLP


class Predictor:
    def __init__(self, out_dir: str | Path):
        out = Path(out_dir)
        with open(out / "preprocessor.pkl", "rb") as f:
            self.pre = pickle.load(f)

        ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
        cfg = Config()
        for k, v in ckpt["config"].items():
            setattr(cfg, k, v)
        self.model = EmbeddingMLP(ckpt["n_numeric"], ckpt["cardinalities"], cfg)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.template = pd.read_pickle(out / "template.pkl")
        self.mu = float(ckpt["mu"])
        self.sd = float(ckpt["sd"])

    def predict_with_row(self, updates: dict) -> tuple[float, pd.DataFrame]:
        """Fill defaults from the template, apply user updates, predict (USD)."""
        row = self.template.copy()
        for key, value in updates.items():
            if key in row.columns:
                row[key] = value

        xn, xc, _ = self.pre.transform(row)
        with torch.no_grad():
            out = self.model(
                torch.from_numpy(xn.astype(np.float32)),
                torch.from_numpy(xc.astype(np.int64)),
            ).item()
        price = float(np.expm1(out * self.sd + self.mu))
        return price, row

    def predict(self, updates: dict) -> float:
        return self.predict_with_row(updates)[0]
