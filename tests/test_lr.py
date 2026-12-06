"""Checks for the from-scratch LR models (proposal §3.2–3.6).

sklearn LogisticRegression is used here only as a reference (CLAUDE.md §11).
Lambda mapping: our (1/N) sum c_i loss_i + (lam/2)||w||^2 equals sklearn's
C sum c_i loss_i + (1/2)||w||^2 up to scale when C = 1 / (N lam); both leave the intercept unpenalized.
Wine comes from sklearn.datasets (same UCI data) so the tests run offline.
"""
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression

from src import config
from src.data import kfold, make_grid_cell, standardize
from src.models import (BinaryLogisticRegression, OvALogisticRegression, OvOLogisticRegression,
                        SoftmaxLogisticRegression, pairwise_coupling)
from src.models.lr_binary import balanced_binary_weights
from src.models.lr_multiclass import balanced_multiclass_weights


@pytest.fixture(scope="module")
def wine():
    X, y = load_wine(return_X_y=True)
    (Xs,) = standardize(X)
    return Xs, y


@pytest.mark.parametrize("lam", [1e-1, 1e-2])
@pytest.mark.parametrize("cw", [None, "balanced"])
def test_binary_matches_sklearn(wine, lam, cw):
    X, y = wine
    yb = (y == 0).astype(int)
    m = BinaryLogisticRegression(lam, class_weight=cw).fit(X, yb)
    assert m.converged_ and m.n_iter_ < config.LR_MAX_ITER
    sk = LogisticRegression(C=1 / (len(y) * lam), class_weight=cw, tol=1e-12,
                            max_iter=100_000).fit(X, yb)
    w_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
    assert np.abs(m.coef_ - w_sk).max() < 1e-3
    # our optimum is at least as good as sklearn's under our own objective
    m_sk = BinaryLogisticRegression(lam, class_weight=cw)
    m_sk.coef_ = w_sk
    assert m.loss(X, yb) <= m_sk.loss(X, yb) + 1e-8


def test_binary_gradient_matches_finite_differences(wine):
    X, y = wine
    yb = (y == 1).astype(int)
    m = BinaryLogisticRegression(0.05, class_weight="balanced", max_iter=3).fit(X, yb)
    w = m.coef_.copy()
    eps = 1e-6
    num = np.zeros_like(w)
    for k in range(len(w)):
        e = np.zeros_like(w)
        e[k] = eps
        m.coef_ = w + e
        lp = m.loss(X, yb)
        m.coef_ = w - e
        lm = m.loss(X, yb)
        num[k] = (lp - lm) / (2 * eps)
    m.coef_ = w
    # analytic gradient (same formula as in fit)
    from src.models.lr_binary import add_bias, sigmoid
    Xb = add_bias(X)
    c = balanced_binary_weights(yb.astype(float))
    g = Xb.T @ (c * (sigmoid(Xb @ w) - yb)) / len(yb) + 0.05 * np.r_[0.0, w[1:]]
    assert np.allclose(g, num, atol=1e-6)


def test_bias_not_penalized():
    # With an unpenalized bias, d/db = mean(s(w^T x) - y) = 0 at the optimum, so the mean
    # predicted probability equals the base rate for any lambda (false if the bias were shrunk).
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 3)) + 1.0
    y = (rng.random(400) < 0.2).astype(int)
    m = BinaryLogisticRegression(10.0, max_iter=50_000).fit(X, y)
    assert m.converged_
    assert np.abs(m.coef_[1:]).max() < 0.05
    assert np.isclose(m.predict_proba(X)[:, 1].mean(), y.mean(), atol=1e-5)


@pytest.mark.parametrize("cw", [None, "balanced"])
def test_softmax_matches_sklearn(wine, cw):
    X, y = wine
    lam = 1e-2
    m = SoftmaxLogisticRegression(lam, class_weight=cw).fit(X, y)
    assert m.converged_
    sk = LogisticRegression(C=1 / (len(y) * lam), class_weight=cw, tol=1e-12,
                            max_iter=100_000).fit(X, y)
    assert np.abs(m.predict_proba(X) - sk.predict_proba(X)).max() < 1e-3


def test_balanced_weights_formulas():
    y = np.array([0, 0, 0, 1, 2, 2])
    assert np.allclose(balanced_multiclass_weights(y, 3), 6 / (3 * np.array([3, 3, 3, 1, 2, 2])))
    yb = np.array([1, 0, 0, 0])
    assert np.allclose(balanced_binary_weights(yb), [2.0, 4 / 6, 4 / 6, 4 / 6])


def test_coupling_recovers_consistent_probabilities():
    rng = np.random.default_rng(0)
    K = 5
    P = rng.dirichlet(np.ones(K), size=100)
    R = P[:, :, None] / (P[:, :, None] + P[:, None, :])
    Q, _, conv = pairwise_coupling(R, rng.integers(10, 100, (K, K)).astype(float))
    assert conv
    assert np.allclose(Q.sum(axis=1), 1)
    assert np.abs(Q - P).max() < 1e-4


@pytest.mark.parametrize("make", [
    lambda: OvALogisticRegression(1e-2),
    lambda: OvALogisticRegression(1e-2, aggregation="softmax_logits", class_weight="balanced"),
    lambda: OvOLogisticRegression(1e-2, aggregation="vote"),
    lambda: OvOLogisticRegression(1e-2, aggregation="coupling", class_weight="balanced"),
    lambda: SoftmaxLogisticRegression(1e-2),
    lambda: SoftmaxLogisticRegression(1e-2, class_weight="balanced"),
])
def test_multiclass_interface_and_accuracy_on_wine(wine, make):
    X, y = wine
    acc = []
    for sp in kfold(y, seed=0):
        Xtr, Xte = X[sp.train], X[sp.test]
        m = make().fit(Xtr, y[sp.train])
        pred, P = m.predict(Xte), m.predict_proba(Xte)
        assert pred.shape == (len(sp.test),) and pred.dtype == np.int64
        assert P.shape == (len(sp.test), 3)
        assert np.allclose(P.sum(axis=1), 1) and (P >= 0).all()
        assert m.converged_ and isinstance(m.n_iter_, int)
        acc.append((pred == y[sp.test]).mean())
    assert np.mean(acc) > 0.95


def test_ova_raw_has_no_distribution(wine):
    X, y = wine
    m = OvALogisticRegression(1e-2, aggregation="raw").fit(X, y)
    with pytest.raises(ValueError):
        m.predict_proba(X)
    # A4 changes probabilities only: argmax is the same for every normalization
    m2 = OvALogisticRegression(1e-2, aggregation="sum_norm").fit(X, y)
    assert np.array_equal(m.predict(X), np.argmax(m2.predict_proba(X), axis=1))


def test_ovo_vote_and_coupling_agree_on_easy_data():
    d = make_grid_cell("balanced", "low", seed=0)
    (X,) = standardize(d.X)
    vote = OvOLogisticRegression(1e-2, aggregation="vote").fit(X, d.y)
    coup = OvOLogisticRegression(1e-2, aggregation="coupling").fit(X, d.y)
    assert (vote.predict(X) == coup.predict(X)).mean() > 0.99
    P = vote.predict_proba(X)
    assert np.allclose(P * 6, np.round(P * 6))  # P = 2v / (K(K-1)) = v / 6 for K=4


def test_ovo_tie_break_uses_summed_confidence():
    # K=3 cycle: every class gets one vote; class with largest sum_j r_ij must win.
    m = OvOLogisticRegression(0.0, aggregation="vote", n_classes=3)
    m.K_ = 3
    m.pairs_ = [(0, 1), (0, 2), (1, 2)]
    # r_01 = 0.9 (0 beats 1), r_02 = 0.4 (2 beats 0), r_12 = 0.55 (1 beats 2)
    logit = lambda p: np.log(p / (1 - p))
    m.coef_ = np.array([[logit(0.9), logit(0.4), logit(0.55)]])  # bias only, no features
    X = np.zeros((1, 0))
    # sums: class0 = 0.9 + 0.4 = 1.3, class1 = 0.1 + 0.55 = 0.65, class2 = 0.6 + 0.45 = 1.05
    assert m.predict_vote(X)[0] == 0
