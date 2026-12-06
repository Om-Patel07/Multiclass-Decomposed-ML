import csv

import numpy as np
import pytest

from src import config
from src.data import (inner_kfold, kfold, load, make_2d, make_grid, make_grid_cell,
                      make_scaling, standardize, train_val_test)
from src.data.synthetic import simplex_means
from src.results import COLUMNS, append_rows, new_run_id


@pytest.mark.parametrize("K", [3, 4, 7, 20])
def test_simplex_equidistant(K):
    M = simplex_means(K, max(10, K - 1), delta_mu=2.5)
    D = np.linalg.norm(M[:, None] - M[None], axis=-1)
    off = D[~np.eye(K, dtype=bool)]
    assert np.allclose(off, 2.5)
    assert np.allclose(M.mean(axis=0), 0)


def test_simplex_rejects_low_dim():
    with pytest.raises(ValueError):
        simplex_means(20, 10, 1.0)


def test_grid_shapes_priors_and_determinism():
    grid = make_grid(seed=0)
    assert len(grid) == 9
    for (imb, _), ds in grid.items():
        assert ds.X.shape == (config.SYN_N, config.SYN_D)
        freq = np.bincount(ds.y, minlength=4) / len(ds.y)
        assert np.allclose(freq, config.IMBALANCE_LEVELS[imb], atol=0.03)
    a = make_grid_cell("severe", "high", 3)
    b = make_grid_cell("severe", "high", 3)
    c = make_grid_cell("severe", "high", 4)
    assert np.array_equal(a.X, b.X) and not np.array_equal(a.X, c.X)


def test_2d_and_scaling():
    ds = make_2d(0)
    assert ds.X.shape == (config.SYN2D_N, 2) and ds.K == 3
    for K in config.SCALING_KS:
        s = make_scaling(K, 0)
        assert s.X.shape == (config.SCALING_N, max(10, K - 1))
        assert set(np.unique(s.y)) == set(range(K))


def test_standardize_uses_train_only():
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(5, 3, (100, 4)), rng.normal(-5, 1, (50, 4))
    Ztr, Zte = standardize(Xtr, Xte)
    assert np.allclose(Ztr.mean(0), 0) and np.allclose(Ztr.std(0), 1)
    assert np.allclose(Zte, (Xte - Xtr.mean(0)) / Xtr.std(0))


def test_splits_disjoint_and_stratified():
    y = make_grid_cell("severe", "medium", 0).y
    folds = kfold(y, seed=0)
    assert len(folds) == 5
    all_test = np.concatenate([f.test for f in folds])
    assert np.array_equal(np.sort(all_test), np.arange(len(y)))
    for f in folds:
        assert not set(f.train) & set(f.test)
        for g in inner_kfold(y, f.train, seed=0):
            assert set(g.train) | set(g.test) == set(f.train)
    s = train_val_test(y, seed=0)
    assert len(s.train) + len(s.val) + len(s.test) == len(y)
    assert not (set(s.train) & set(s.val) or set(s.train) & set(s.test) or set(s.val) & set(s.test))


def test_results_csv(tmp_path):
    p = tmp_path / "r.csv"
    rid = new_run_id()
    append_rows([{"run_id": rid, "dataset": "wine", "seed": 0,
                  "per_class_recall": [1.0, 0.5, 0.9]}], p)
    append_rows([{"run_id": rid, "dataset": "glass", "seed": 1}], p)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    assert list(rows[0]) == COLUMNS and len(rows) == 2
    assert rows[0]["run_id"] == rid and rows[0]["git_commit"] and rows[0]["timestamp"]
    with pytest.raises(KeyError):
        append_rows([{"run_id": rid, "bogus": 1}], p)
    with pytest.raises(KeyError):
        append_rows([{"dataset": "wine"}], p)


@pytest.mark.parametrize("name", ["dry_bean", "glass", "wine"])
def test_uci_loaders(name):
    ds = load(name)  # shape check against proposal Table 1 is inside load()
    assert ds.y.min() == 0 and ds.y.max() == ds.K - 1
    assert not np.isnan(ds.X).any()
