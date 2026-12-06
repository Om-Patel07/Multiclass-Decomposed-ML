"""From-scratch L2-regularized binary logistic regression (proposal §3.1, §3.2, §3.6).

    L_bin(w) = -(1/N) sum_i c_i [y_i log s(w^T x_i) + (1 - y_i) log(1 - s(w^T x_i))] + (lam/2) ||w||^2
    grad     =  (1/N) sum_i c_i (s(w^T x_i) - y_i) x_i + lam * w
    L       <=  (c_max / (4N)) ||X||_2^2 + lam                        (step eta = 1/L)

Inputs are augmented as x <- [1, x]; the bias w[0] is excluded from the L2 penalty.
The solver is plain batch gradient descent from zero init, stopping when ||grad||_2 < 1e-5
or after T = config.LR_MAX_ITER = 30000 iterations (proposal: 5000; see CLAUDE.md §9). The same solver is used by every LR variant (src.models.lr_multiclass).
NumPy only: sklearn LogisticRegression is used in tests as a correctness check, never here.
"""
import numpy as np

from src import config


def add_bias(X: np.ndarray) -> np.ndarray:
    """x_i <- [1, x_i]."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def penalty_mask(shape) -> np.ndarray:
    """1 for penalized entries, 0 for the bias row (row 0 of w or W)."""
    m = np.ones(shape)
    m[0] = 0.0
    return m


def gradient_descent(grad_fn, w0: np.ndarray, L: float, tol: float = config.LR_TOL,
                     max_iter: int = config.LR_MAX_ITER):
    """Shared solver (proposal §3.6): w <- w - (1/L) grad(w).

    Stops when ||grad(w)||_2 < tol (checked before each step) or after max_iter steps.
    Returns (w, n_iter, converged, final_grad_norm).
    """
    w = w0.copy()
    eta = 1.0 / L
    for t in range(max_iter + 1):
        g = grad_fn(w)
        gnorm = float(np.linalg.norm(g))
        if gnorm < tol:
            return w, t, True, gnorm
        if t == max_iter:
            break
        w -= eta * g
    return w, max_iter, False, gnorm


def balanced_binary_weights(y01: np.ndarray) -> np.ndarray:
    """c_i = N' / (2 N'_{y_i}) inside a binary sub-problem (proposal §3.1)."""
    n = len(y01)
    n1 = y01.sum()
    n0 = n - n1
    return np.where(y01 == 1, n / (2.0 * n1), n / (2.0 * n0))


class BinaryLogisticRegression:
    """Binary L2 LR, labels in {0, 1}.

    lam:          L2 strength (lambda); bias not penalized.
    class_weight: None (c_i = 1) or "balanced" (c_i = N' / (2 N'_{y_i})).
    fit(..., sample_weight) multiplies the class weights if both are given.

    After fit: coef_ (d+1,) with bias first, n_iter_, converged_, grad_norm_, lipschitz_.
    """

    def __init__(self, lam: float, class_weight=None, tol: float = config.LR_TOL,
                 max_iter: int = config.LR_MAX_ITER):
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        self.lam = float(lam)
        self.class_weight = class_weight
        self.tol = tol
        self.max_iter = max_iter

    def _weights(self, y01, sample_weight):
        c = np.ones(len(y01))
        if self.class_weight == "balanced":
            c = balanced_binary_weights(y01)
        if sample_weight is not None:
            c = c * np.asarray(sample_weight, dtype=np.float64)
        return c

    def fit(self, X, y, sample_weight=None):
        y01 = np.asarray(y, dtype=np.float64)
        if not np.isin(y01, (0.0, 1.0)).all():
            raise ValueError("binary LR expects labels in {0, 1}")
        if y01.min() == y01.max():
            raise ValueError("binary LR needs both classes in the training data")
        Xb = add_bias(np.asarray(X, dtype=np.float64))
        n = Xb.shape[0]
        c = self._weights(y01, sample_weight)
        mask = penalty_mask(Xb.shape[1])
        lam = self.lam

        def grad(w):
            r = c * (sigmoid(Xb @ w) - y01)
            return Xb.T @ r / n + lam * mask * w

        self.lipschitz_ = c.max() / (4.0 * n) * np.linalg.norm(Xb, 2) ** 2 + lam
        w, self.n_iter_, self.converged_, self.grad_norm_ = gradient_descent(
            grad, np.zeros(Xb.shape[1]), self.lipschitz_, self.tol, self.max_iter)
        self.coef_ = w
        self._c = c
        return self

    def loss(self, X, y, sample_weight=None):
        """Training objective L_bin at the fitted w (for checks)."""
        y01 = np.asarray(y, dtype=np.float64)
        c = self._weights(y01, sample_weight)
        z = add_bias(np.asarray(X, dtype=np.float64)) @ self.coef_
        # -[y log s(z) + (1-y) log(1-s(z))] = logaddexp(0, z) - y z
        nll = np.mean(c * (np.logaddexp(0.0, z) - y01 * z))
        return nll + 0.5 * self.lam * np.sum(self.coef_[1:] ** 2)

    def decision_function(self, X):
        """w^T x (logit)."""
        return add_bias(np.asarray(X, dtype=np.float64)) @ self.coef_

    def predict_proba(self, X):
        """(n, 2) array [P(y=0), P(y=1)]."""
        p1 = sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(np.int64)
