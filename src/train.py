"""K-fold training of the embedding MLP with early stopping.

The preprocessor is refit inside every fold on that fold's training split,
so validation/test data never influence imputation or scaling statistics.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

from .config import Config
from .data import Preprocessor, ORDINAL_MAPS
from .model import EmbeddingMLP


def _loader(x_num, x_cat, y, batch_size, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(x_num.astype(np.float32)),
        torch.from_numpy(x_cat.astype(np.int64)),
        torch.from_numpy(y.astype(np.float32)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _predict(model, x_num, x_cat, batch_size, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_num), batch_size):
            xn = torch.from_numpy(x_num[i:i + batch_size]).to(device)
            xc = torch.from_numpy(x_cat[i:i + batch_size]).to(device)
            preds.append(model(xn, xc).cpu().numpy())
    return np.concatenate(preds)


def _fit_fold(model, train_loader, val_loader, cfg, device):
    """Train one fold with early stopping on validation MSE (log space)."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_scheduler_step, gamma=cfg.lr_scheduler_gamma
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    epochs_no_improve = 0
    history = []

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        for xn, xc, y in train_loader:
            xn, xc, y = xn.to(device), xc.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xn, xc), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
        train_loss = running / len(train_loader.dataset)
        scheduler.step()

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xn, xc, y in val_loader:
                xn, xc, y = xn.to(device), xc.to(device), y.to(device)
                val_running += criterion(model(xn, xc), y).item() * len(y)
        val_loss = val_running / len(val_loader.dataset)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_val


def cross_validate(train_df, test_df, feats, cfg: Config, logger=None):
    """Run K-fold CV.  Returns log-space OOF predictions, averaged test
    predictions and the per-fold history of the first fold."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    y_log = np.log1p(train_df[cfg.target].to_numpy(dtype=np.float64))
    oof = np.zeros(len(train_df), dtype=np.float64)
    test_pred = np.zeros(len(test_df), dtype=np.float64)
    first_fold_history: list[dict] = []
    fold_val_losses: list[float] = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_df), start=1):
        pre = Preprocessor(
            ORDINAL_MAPS, cfg.skew_threshold, cfg.missing_threshold
        ).fit(train_df.iloc[tr_idx][feats])

        xn_tr, xc_tr, cards = pre.transform(train_df.iloc[tr_idx][feats])
        xn_va, xc_va, _ = pre.transform(train_df.iloc[va_idx][feats])
        xn_te, xc_te, _ = pre.transform(test_df[feats])

        # standardise the target on the training split only (stabilises training)
        y_tr = y_log[tr_idx]
        y_va = y_log[va_idx]
        mu, sd = float(y_tr.mean()), float(y_tr.std() or 1.0)
        y_tr_s = (y_tr - mu) / sd
        y_va_s = (y_va - mu) / sd

        train_loader = _loader(xn_tr, xc_tr, y_tr_s, cfg.batch_size, True)
        val_loader = _loader(xn_va, xc_va, y_va_s, cfg.batch_size, False)

        model = EmbeddingMLP(xn_tr.shape[1], cards, cfg).to(device)
        model, history, best_val = _fit_fold(model, train_loader, val_loader, cfg, device)

        oof[va_idx] = _predict(model, xn_va, xc_va, cfg.batch_size, device) * sd + mu
        test_pred += (_predict(model, xn_te, xc_te, cfg.batch_size, device) * sd + mu) / cfg.n_folds

        if fold == 1:
            first_fold_history = history
        fold_val_losses.append(best_val)
        if logger is not None:
            rmse = np.sqrt(np.mean(((np.expm1(oof[va_idx]) - np.expm1(y_log[va_idx])) ** 2)))
            logger.info(
                "Fold %d | val MSE(scaled)=%.5f | val RMSE($)=%.2f | epochs=%d",
                fold, best_val, rmse, len(history),
            )

    return oof, test_pred, first_fold_history, fold_val_losses
