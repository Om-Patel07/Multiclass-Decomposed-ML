"""Splits and train-only standardization (proposal §4.1, Table 2).

- Synthetic grid: stratified 5-fold CV per seed.
- Glass, Wine: stratified 5-fold outer CV; inner stratified 3-fold on the outer-train part for tuning.
- Dry Bean: one stratified 70/15/15 train/val/test split per seed.
Every split returns index arrays; standardize() is fit on the train indices only.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config


@dataclass
class Split:
    fold: int
    train: np.ndarray
    test: np.ndarray
    val: np.ndarray | None = None


def standardize(X_train: np.ndarray, *others: np.ndarray):
    """Z-score using X_train statistics only. Constant features get std 1 (no divide by 0)."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return tuple((A - mean) / std for A in (X_train, *others))


def kfold(y: np.ndarray, seed: int, n_splits: int = config.N_OUTER_FOLDS):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [Split(fold=f, train=tr, test=te)
            for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y))]


def inner_kfold(y: np.ndarray, train_idx: np.ndarray, seed: int,
                n_splits: int = config.N_INNER_FOLDS):
    """Inner tuning folds inside an outer-train set. Returned indices index the full dataset."""
    y_tr = y[train_idx]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [Split(fold=f, train=train_idx[a], test=train_idx[b])
            for f, (a, b) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr))]


def train_val_test(y: np.ndarray, seed: int, fractions=config.DRY_BEAN_SPLIT) -> Split:
    f_tr, f_val, f_te = fractions
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=f_tr, stratify=y, random_state=seed)
    val, te = train_test_split(rest, test_size=f_te / (f_val + f_te), stratify=y[rest],
                               random_state=seed)
    return Split(fold=0, train=tr, test=te, val=val)


def splits_for(name: str, y: np.ndarray, seed: int):
    """Outer evaluation splits for a dataset name, per proposal Table 2."""
    if name == "dry_bean":
        return [train_val_test(y, seed)]
    return kfold(y, seed)
