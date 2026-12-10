"""Checks for the SVM wrappers (proposal §3.7) and evaluation code (§4.4). Runs offline:
Wine comes from sklearn.datasets, synthetic data from src.data."""
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss as sk_log_loss
from sklearn.svm import SVC

from src import config
from src.data import kfold, make_grid_cell, standardize
from src.eval import (balanced_accuracy, ece, evaluate_split, log_loss, macro_f1,
                      ova_imbalance_ratio, paired_wilcoxon, reliability_curve, tune)
from src.models import LinearSVMOvA, LinearSVMOvO, OvALogisticRegression, RBFSVMOvA, RBFSVMOvO
from src.models.svm import svm_grid


@pytest.fixture(scope="module")
def wine():
    X, y = load_wine(return_X_y=True)
    (Xs,) = standardize(X)
    return Xs, y


# --------------------------------------------------------------------------- SVM wrappers

@pytest.mark.parametrize("cls", [LinearSVMOvA, LinearSVMOvO, RBFSVMOvO, RBFSVMOvA])
def test_svm_interface_and_accuracy(wine, cls):
    X, y = wine
    accs = []
    for sp in kfold(y, seed=0):
        Xtr, Xte = standardize(X[sp.train], X[sp.test])
        m = cls(C=1.0, n_classes=3).fit(Xtr, y[sp.train])
        p = m.predict(Xte)
        assert p.shape == (len(sp.test),) and p.dtype == np.int64 and set(p) <= {0, 1, 2}
        assert m.decision_function(Xte).shape == (len(sp.test), 3)
        accs.append((p == y[sp.test]).mean())
    assert np.mean(accs) > 0.95
    with pytest.raises(AttributeError):
        m.predict_proba(Xte)


def test_estimator_counts(wine):
    X, y = wine
    assert len(LinearSVMOvA().fit(X, y).estimators_) == 3
    assert len(LinearSVMOvO().fit(X, y).estimators_) == 3
    ds = make_grid_cell("balanced", "low", 0)
    assert len(RBFSVMOvO().fit(ds.X, ds.y).estimators_) == 6   # K(K-1)/2 for K=4


def test_rbf_ovo_matches_sklearn_svc(wine):
    """Our OvO loop over binary SVCs should agree with libsvm's built-in OvO SVC
    (same pairwise problems; tie rules differ only on exact ties)."""
    X, y = wine
    sp = kfold(y, seed=1)[0]
    Xtr, Xte = standardize(X[sp.train], X[sp.test])
    ours = RBFSVMOvO(C=1.0, gamma_mult=1.0).fit(Xtr, y[sp.train]).predict(Xte)
    ref = SVC(C=1.0, gamma=1.0 / X.shape[1]).fit(Xtr, y[sp.train]).predict(Xte)
    assert (ours == ref).mean() >= 0.97


def test_svm_balanced_weights_help_minority():
    ds = make_grid_cell("severe", "high", 0)
    sp = kfold(ds.y, 0)[0]
    Xtr, Xte = standardize(ds.X[sp.train], ds.X[sp.test])
    r = {}
    for cw in (None, "balanced"):
        p = LinearSVMOvA(C=1.0, class_weight=cw, n_classes=4).fit(Xtr, ds.y[sp.train]).predict(Xte)
        r[cw] = (p[ds.y[sp.test] == 3] == 3).mean()
    assert r["balanced"] >= r[None]


def test_ovo_tie_break_is_lexicographic():
    m = LinearSVMOvO(n_classes=3)
    m.K_, m.pairs_ = 3, [(0, 1), (0, 2), (1, 2)]
    # 3-way cycle: each class gets exactly one vote; class 2 has the largest summed margin
    F = np.array([[0.1, -0.1, 0.5]])   # 0 beats 1, 2 beats 0, 1 beats 2
    m.raw_decisions = lambda X: F
    s = m.decision_function(None)
    assert np.allclose(np.floor(s), 1)  # one vote each
    # summed confidence: c0 = 0.1 - 0.1 = 0, c1 = -0.1 + 0.5 = 0.4, c2 = 0.1 - 0.5 = -0.4
    assert m.predict(None)[0] == 1


# --------------------------------------------------------------------------- metrics

def test_classification_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    p = np.where(rng.random(300) < 0.7, y, rng.integers(0, 4, 300))
    assert macro_f1(y, p, 4) == pytest.approx(f1_score(y, p, average="macro"))
    assert balanced_accuracy(y, p, 4) == pytest.approx(balanced_accuracy_score(y, p))


def test_log_loss_and_ece():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(3), size=20000)
    y = np.array([rng.choice(3, p=row) for row in P])   # perfectly calibrated by construction
    assert log_loss(y, P) == pytest.approx(sk_log_loss(y, P, labels=[0, 1, 2]))
    assert ece(y, P) < 0.02
    # overconfident one-hot predictions that are 60% right -> ECE ~= 0.4
    y2 = rng.integers(0, 3, 1000)
    pred = np.where(rng.random(1000) < 0.6, y2, (y2 + 1) % 3)
    assert ece(y2, np.eye(3)[pred]) == pytest.approx(1 - (pred == y2).mean())


def test_reliability_bins():
    P = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    c = reliability_curve(np.array([0, 1, 1]), P, n_bins=config.ECE_BINS)
    assert c["count"].sum() == 3 and len(c["count"]) == config.ECE_BINS
    assert c["count"][-1] == 2   # confidence 1.0 falls in the last bin (14/15, 1]


def test_ova_imbalance_ratio():
    y = np.array([0] * 75 + [1] * 15 + [2] * 7 + [3] * 3)
    rho = ova_imbalance_ratio(y, 4)
    assert rho[3] == pytest.approx(97 / 3) and rho[0] == pytest.approx(25 / 75)


# --------------------------------------------------------------------------- tuning / evaluate

def test_tune_picks_from_grid_and_never_sees_test(wine):
    X, y = wine
    sp = kfold(y, 0)[0]
    from src.data import inner_kfold
    folds = inner_kfold(y, sp.train, 0)
    assert not (set(np.concatenate([f.test for f in folds])) & set(sp.test))
    best, table = tune(lambda **hp: LinearSVMOvO(**hp), svm_grid("linear_svm"), X, y, folds, 3)
    assert best in [t["params"] for t in table] and len(table) == len(config.SVM_C_GRID)


def test_evaluate_split_rows(wine):
    X, y = wine
    sp = kfold(y, 0)[0]
    row, proba = evaluate_split(RBFSVMOvO(), X, y, sp, 3, extra={"learner": "rbf_svm"})
    assert proba is None and "ece" not in row and 0 <= row["macro_f1"] <= 1
    row, proba = evaluate_split(OvALogisticRegression(1e-2), X, y, sp, 3)
    assert proba.shape == (len(sp.test), 3) and "ece" in row and "converged" in row


def test_paired_wilcoxon():
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(5):
        for fold in range(5):
            base = rng.random()
            rows += [{"dataset": "d", "seed": seed, "fold": fold, "learner": "lr",
                      "class_weight": "none", "ablation": "none", "strategy": s,
                      "macro_f1": base + (0.05 if s == "softmax" else 0)}
                     for s in ("ova", "softmax")]
    df = pd.DataFrame(rows)
    # default: folds averaged within each seed -> 5 independent pairs (exact two-sided p = 2/32)
    r = paired_wilcoxon(df, "macro_f1", "strategy", "softmax", "ova")
    assert r["n_pairs"] == 5 and r["median_diff"] == pytest.approx(0.05)
    assert r["p_value"] == pytest.approx(0.0625)
    # fold-level pairing (older analysis) still available
    r = paired_wilcoxon(df, "macro_f1", "strategy", "softmax", "ova", unit="fold")
    assert r["n_pairs"] == 25 and r["median_diff"] == pytest.approx(0.05) and r["p_value"] < 1e-4