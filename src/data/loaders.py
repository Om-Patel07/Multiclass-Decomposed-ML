"""UCI loaders for Dry Bean, Glass and Wine (proposal §4.1, Table 1).

First call downloads from the UCI ML Repository and caches to data/raw/<name>.csv.
Labels are encoded to 0..K-1 in sorted order of the original class values.
No scaling here: standardize per split with src.data.splits.standardize (train stats only).
"""
import numpy as np
import pandas as pd

from src import config
from src.data.synthetic import Dataset

# Expected shapes from proposal Table 1, checked on every load.
EXPECTED = {"dry_bean": (13611, 16, 7), "glass": (214, 9, 6), "wine": (178, 13, 3)}


def _fetch(name: str) -> pd.DataFrame:
    path = config.DATA_RAW / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    from ucimlrepo import fetch_ucirepo

    repo = fetch_ucirepo(id=config.UCI_IDS[name])
    X = repo.data.features
    y = repo.data.targets.iloc[:, 0].rename("target")
    df = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load(name: str) -> Dataset:
    if name not in config.UCI_IDS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(config.UCI_IDS)}")
    df = _fetch(name)
    X = df.drop(columns="target").to_numpy(dtype=np.float64)
    classes, y = np.unique(df["target"].to_numpy(), return_inverse=True)
    n, d, k = EXPECTED[name]
    if X.shape != (n, d) or len(classes) != k:
        raise RuntimeError(f"{name}: got X{X.shape}, K={len(classes)}; expected ({n}, {d}), K={k}")
    return Dataset(name=name, X=X, y=y.astype(np.int64), K=k,
                   meta={"classes": classes.tolist(),
                         "feature_names": [c for c in df.columns if c != "target"]})


def load_dry_bean() -> Dataset:
    return load("dry_bean")


def load_glass() -> Dataset:
    return load("glass")


def load_wine() -> Dataset:
    return load("wine")
