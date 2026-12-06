"""From-scratch multiclass logistic regression: OvA, OvO, Softmax (proposal §3.3–3.6).

All three use the same binary/multinomial L2 objective family, the same solver
(gradient descent, step 1/L, zero init, ||grad|| < 1e-5 or T = 30000) and the same lambda,
so only the multiclass strategy differs (CLAUDE.md §1, controlled study).

Shared interface (CLAUDE.md §8):
    model.fit(X, y, sample_weight=None)      y in 0..K-1, X already standardized
    model.predict(X)       -> (n,) int labels
    model.predict_proba(X) -> (n, K), rows sum to 1
After fit every model has n_iter_ (max over sub-problems) and converged_ (all sub-problems).
"""
import numpy as np

from src import config
from src.models.lr_binary import (BinaryLogisticRegression, add_bias, gradient_descent,
                                  penalty_mask, sigmoid)


def _n_classes(y, n_classes):
    return int(n_classes) if n_classes is not None else int(np.max(y)) + 1


def balanced_multiclass_weights(y: np.ndarray, K: int) -> np.ndarray:
    """c_i = N / (K N_{y_i}) (proposal §3.1)."""
    counts = np.bincount(y, minlength=K).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"balanced weights need every class in training data; counts={counts}")
    return len(y) / (K * counts[y])


def _softmax_rows(Z):
    Z = Z - Z.max(axis=1, keepdims=True)  # max-subtraction trick
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- OvA (§3.3)

class OvALogisticRegression:
    """K binary LRs, class k vs rest, each on all N points.

    aggregation (Ablation A4) sets how predict_proba turns scores s_k = sigmoid(w_k^T x)
    into probabilities:
        "raw"            s_k itself; not a distribution, so predict_proba raises (argmax only)
        "sum_norm"       s_k / sum_j s_j                          (DEFAULT, used for log-loss/ECE)
        "softmax_logits" softmax(w_k^T x)
    predict is argmax_k w_k^T x for every aggregation, so A4 changes probabilities only.
    class_weight="balanced" uses the binary c_i = N'/(2 N'_{y_i}) inside each sub-problem.
    """

    AGGREGATIONS = ("raw", "sum_norm", "softmax_logits")

    def __init__(self, lam: float, class_weight=None, aggregation: str = "sum_norm",
                 n_classes=None, tol: float = config.LR_TOL, max_iter: int = config.LR_MAX_ITER):
        if aggregation not in self.AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {self.AGGREGATIONS}")
        self.lam, self.class_weight, self.aggregation = lam, class_weight, aggregation
        self.n_classes, self.tol, self.max_iter = n_classes, tol, max_iter

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        self.K_ = _n_classes(y, self.n_classes)
        self.estimators_ = [
            BinaryLogisticRegression(self.lam, self.class_weight, self.tol, self.max_iter)
            .fit(X, (y == k).astype(np.int64), sample_weight)
            for k in range(self.K_)
        ]
        self.coef_ = np.column_stack([e.coef_ for e in self.estimators_])  # (d+1, K)
        self.n_iter_ = max(e.n_iter_ for e in self.estimators_)
        self.converged_ = all(e.converged_ for e in self.estimators_)
        return self

    def decision_function(self, X):
        """(n, K) logits w_k^T x."""
        return add_bias(np.asarray(X, dtype=np.float64)) @ self.coef_

    def scores(self, X):
        """(n, K) raw scores s_k = sigmoid(w_k^T x)."""
        return sigmoid(self.decision_function(X))

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1).astype(np.int64)

    def predict_proba(self, X):
        Z = self.decision_function(X)
        if self.aggregation == "sum_norm":
            S = sigmoid(Z)
            return S / S.sum(axis=1, keepdims=True)
        if self.aggregation == "softmax_logits":
            return _softmax_rows(Z)
        raise ValueError("aggregation='raw' gives scores, not a distribution; use scores()")


# --------------------------------------------------------------------------- OvO (§3.4)

def pairwise_coupling(R: np.ndarray, n_pair: np.ndarray, tol: float = config.COUPLING_TOL,
                      max_iter: int = config.COUPLING_MAX_ITER):
    """Hastie & Tibshirani (1998) pairwise coupling, vectorized over samples.

    R:      (n, K, K) with R[:, i, j] = r_ij(x), R[:, j, i] = 1 - r_ij, diagonal ignored.
    n_pair: (K, K) weights n_ij = N_i + N_j.
    Starts from uniform p; each sweep does, for i = 1..K,
        p_i <- p_i * (sum_{j!=i} n_ij r_ij) / (sum_{j!=i} n_ij mu_ij),  mu_ij = p_i/(p_i+p_j),
        p   <- p / sum(p)
    and stops (per sample) when ||p_new - p_old||_1 < tol over a sweep.
    Returns (P (n, K), n_sweeps used by the slowest sample, all_converged).
    """
    n, K, _ = R.shape
    off = ~np.eye(K, dtype=bool)
    Nw = np.where(off, n_pair, 0.0)                            # zero diagonal
    num = np.einsum("ij,nij->ni", Nw, R)                       # sum_j n_ij r_ij, fixed
    P = np.full((n, K), 1.0 / K)
    active = np.ones(n, dtype=bool)
    sweeps = 0
    tiny = np.finfo(np.float64).tiny
    for sweeps in range(1, max_iter + 1):
        idx = np.flatnonzero(active)
        p = P[idx]
        p_old = p.copy()
        for i in range(K):
            mu = p[:, [i]] / np.maximum(p[:, [i]] + p, tiny)    # (m, K): mu_ij for all j
            den = mu @ Nw[i]                                    # sum_j n_ij mu_ij (diag weight 0)
            p[:, i] = p[:, i] * num[idx, i] / np.maximum(den, tiny)
            p /= p.sum(axis=1, keepdims=True)
        P[idx] = p
        done = np.abs(p - p_old).sum(axis=1) < tol
        active[idx[done]] = False
        if not active.any():
            return P, sweeps, True
    return P, sweeps, False


class OvOLogisticRegression:
    """K(K-1)/2 binary LRs; pair (i, j), i < j, trained only on classes i and j
    (label 1 = class i), giving r_ij(x) = sigmoid(w_ij^T x) and r_ji = 1 - r_ij.

    aggregation (Ablation A1):
        "vote"      predict by majority vote v_i = sum_{j!=i} 1[r_ij > 1/2], ties broken by
                    sum_{j!=i} r_ij; predict_proba = normalized votes 2 v_i / (K(K-1))
        "norm_vote" same predictions and probabilities as "vote" (separate label for the CSV)
        "coupling"  pairwise coupling probabilities (DEFAULT); predict = argmax p
    class_weight="balanced" uses the binary c_i = N'/(2 N'_{y_i}) inside each pair.
    sample_weight, if given, is subset to each pair's points.
    """

    AGGREGATIONS = ("vote", "norm_vote", "coupling")

    def __init__(self, lam: float, class_weight=None, aggregation: str = "coupling",
                 n_classes=None, tol: float = config.LR_TOL, max_iter: int = config.LR_MAX_ITER,
                 coupling_tol: float = config.COUPLING_TOL,
                 coupling_max_iter: int = config.COUPLING_MAX_ITER):
        if aggregation not in self.AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {self.AGGREGATIONS}")
        self.lam, self.class_weight, self.aggregation = lam, class_weight, aggregation
        self.n_classes, self.tol, self.max_iter = n_classes, tol, max_iter
        self.coupling_tol, self.coupling_max_iter = coupling_tol, coupling_max_iter

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        self.K_ = K = _n_classes(y, self.n_classes)
        self.class_counts_ = np.bincount(y, minlength=K)
        self.pairs_ = [(i, j) for i in range(K) for j in range(i + 1, K)]
        self.estimators_ = []
        for i, j in self.pairs_:
            m = (y == i) | (y == j)
            est = BinaryLogisticRegression(self.lam, self.class_weight, self.tol, self.max_iter)
            est.fit(X[m], (y[m] == i).astype(np.int64), None if sw is None else sw[m])
            self.estimators_.append(est)
        self.coef_ = np.column_stack([e.coef_ for e in self.estimators_])  # (d+1, K(K-1)/2)
        self.n_iter_ = max(e.n_iter_ for e in self.estimators_)
        self.converged_ = all(e.converged_ for e in self.estimators_)
        return self

    def pairwise_probs(self, X):
        """(n, K, K) matrix R with R[:, i, j] = r_ij, R[:, j, i] = 1 - r_ij, diagonal 0."""
        r = sigmoid(add_bias(np.asarray(X, dtype=np.float64)) @ self.coef_)  # (n, n_pairs)
        R = np.zeros((r.shape[0], self.K_, self.K_))
        I, J = np.array(self.pairs_).T
        R[:, I, J] = r
        R[:, J, I] = 1.0 - r
        return R

    def _votes(self, R):
        off = ~np.eye(self.K_, dtype=bool)
        v = ((R > 0.5) & off).sum(axis=2)
        conf = (R * off).sum(axis=2)
        return v, conf

    def predict_vote(self, X):
        v, conf = self._votes(self.pairwise_probs(X))
        # Lexicographic argmax: votes first, summed confidence breaks ties.
        # conf <= K - 1, so conf / K < 1 never outweighs one vote.
        key = v + conf / self.K_
        return np.argmax(key, axis=1).astype(np.int64)

    def coupling_proba(self, X):
        n_pair = self.class_counts_[:, None] + self.class_counts_[None, :]
        P, self.coupling_sweeps_, self.coupling_converged_ = pairwise_coupling(
            self.pairwise_probs(X), n_pair.astype(np.float64), self.coupling_tol,
            self.coupling_max_iter)
        return P

    def predict(self, X):
        if self.aggregation == "coupling":
            return np.argmax(self.coupling_proba(X), axis=1).astype(np.int64)
        return self.predict_vote(X)

    def predict_proba(self, X):
        if self.aggregation == "coupling":
            return self.coupling_proba(X)
        v, _ = self._votes(self.pairwise_probs(X))
        return 2.0 * v / (self.K_ * (self.K_ - 1))


# --------------------------------------------------------------------------- Softmax (§3.5)

class SoftmaxLogisticRegression:
    """Multinomial LR, all W = [w_1..w_K] learned jointly.

        L(W)     = -(1/N) sum_i c_i sum_k y_ik log mu_ik + (lam/2) ||W||_F^2   (bias row unpenalized)
        grad_w_k =  (1/N) sum_i c_i (mu_ik - y_ik) x_i + lam w_k
        L       <=  (c_max / (2N)) ||X||_2^2 + lam                            (Bohning)
    class_weight="balanced" uses c_i = N / (K N_{y_i}).
    """

    def __init__(self, lam: float, class_weight=None, n_classes=None,
                 tol: float = config.LR_TOL, max_iter: int = config.LR_MAX_ITER):
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        self.lam, self.class_weight, self.n_classes = float(lam), class_weight, n_classes
        self.tol, self.max_iter = tol, max_iter

    def _weights(self, y, K, sample_weight):
        c = np.ones(len(y))
        if self.class_weight == "balanced":
            c = balanced_multiclass_weights(y, K)
        if sample_weight is not None:
            c = c * np.asarray(sample_weight, dtype=np.float64)
        return c

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        self.K_ = K = _n_classes(y, self.n_classes)
        Xb = add_bias(np.asarray(X, dtype=np.float64))
        n = Xb.shape[0]
        Y = np.eye(K)[y]
        c = self._weights(y, K, sample_weight)
        mask = penalty_mask((Xb.shape[1], K))
        lam = self.lam

        def grad(W):
            M = _softmax_rows(Xb @ W)
            return Xb.T @ (c[:, None] * (M - Y)) / n + lam * mask * W

        self.lipschitz_ = c.max() / (2.0 * n) * np.linalg.norm(Xb, 2) ** 2 + lam
        W, self.n_iter_, self.converged_, self.grad_norm_ = gradient_descent(
            grad, np.zeros((Xb.shape[1], K)), self.lipschitz_, self.tol, self.max_iter)
        self.coef_ = W  # (d+1, K), bias row first
        return self

    def loss(self, X, y, sample_weight=None):
        y = np.asarray(y)
        Z = self.decision_function(X)
        Z = Z - Z.max(axis=1, keepdims=True)
        logmu = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        c = self._weights(y, self.K_, sample_weight)
        nll = -np.mean(c * logmu[np.arange(len(y)), y])
        return nll + 0.5 * self.lam * np.sum(self.coef_[1:] ** 2)

    def decision_function(self, X):
        return add_bias(np.asarray(X, dtype=np.float64)) @ self.coef_

    def predict_proba(self, X):
        return _softmax_rows(self.decision_function(X))

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1).astype(np.int64)
