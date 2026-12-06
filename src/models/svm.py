"""SVM benchmarks behind the shared model interface (proposal §3.7, CLAUDE.md §3.7, §8).

Exactly three benchmark models (CLAUDE.md §3.7):
    LinearSVMOvA   K binary linear SVMs, class k vs rest
    LinearSVMOvO   K(K-1)/2 binary linear SVMs, one per pair
    RBFSVMOvO      K(K-1)/2 binary RBF SVMs, one per pair
plus RBFSVMOvA, used ONLY in the Track 1C timing study to test H3 (RBF OvO cheaper to train
than OvA). It is not part of the accuracy comparison. Pending team OK, CLAUDE.md §9.

Each binary SVM minimizes the soft-margin hinge objective
    (1/2)||w||^2 + C sum_i max(0, 1 - y_i (w^T phi(x_i) + b)),   k(x, x') = exp(-gamma ||x - x'||^2)
- linear: sklearn LinearSVC(loss="hinge", dual=True) (liblinear, ~linear time, alpha ~ 1).
  Note: liblinear also penalizes the intercept (intercept_scaling=1); logged in CLAUDE.md §9.
- RBF:    sklearn SVC(kernel="rbf") (libsvm, ~quadratic time, alpha ~ 2).

The decomposition loop is written here, not taken from sklearn's OneVsRest/OneVsOne wrappers,
so that OvA and OvO use the same binary learner, the same class weights and the same tie rule
as the from-scratch LR models (controlled study, CLAUDE.md §1):
- OvA predict: argmax_k f_k(x).
- OvO predict: majority vote v_i = sum_{j!=i} 1[f_ij(x) > 0], ties broken by summed
  decision value sum_{j!=i} f_ij(x) (the LR models break ties by summed r_ij).

Interface (CLAUDE.md §8):
    model.fit(X, y, sample_weight=None)   y in 0..K-1, X already standardized
    model.predict(X)          -> (n,) int labels
    model.decision_function(X)-> (n, K) class scores (OvA: f_k; OvO: votes + tie-break)
SVMs have NO predict_proba: the proposal reports classification metrics and timing only
for SVMs (§4.4). Calling predict_proba raises.

class_weight="balanced" uses the binary c_i = N'/(2 N'_{y_i}) inside each sub-problem, the same
rule as the LR models (proposal §3.1), passed to sklearn as sample_weight.
"""
import time

import numpy as np
from sklearn.svm import SVC, LinearSVC

from src import config
from src.models.lr_binary import balanced_binary_weights


def _n_classes(y, n_classes):
    return int(n_classes) if n_classes is not None else int(np.max(y)) + 1


class _DecomposedSVM:
    """Shared OvA / OvO loop over a binary sklearn SVM. Subclasses set STRATEGY, KERNEL."""

    STRATEGY = None   # "ova" | "ovo"
    KERNEL = None     # "linear" | "rbf"

    def __init__(self, C: float = 1.0, gamma_mult: float = 1.0, class_weight=None,
                 n_classes=None, seed: int = 0, tol: float = config.SVM_TOL,
                 max_iter: int = config.SVM_MAX_ITER):
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        self.C, self.gamma_mult, self.class_weight = float(C), float(gamma_mult), class_weight
        self.n_classes, self.seed, self.tol, self.max_iter = n_classes, seed, tol, max_iter

    # ------------------------------------------------------------------ helpers
    @property
    def learner(self):
        return "linear_svm" if self.KERNEL == "linear" else "rbf_svm"

    @property
    def strategy(self):
        return self.STRATEGY

    def hyperparams(self) -> dict:
        """What goes in the results CSV `hyperparams` column."""
        hp = {"C": self.C}
        if self.KERNEL == "rbf":
            hp.update(gamma_mult=self.gamma_mult, gamma=getattr(self, "gamma_", None))
        return hp

    def _binary(self):
        if self.KERNEL == "linear":
            return LinearSVC(C=self.C, loss="hinge", dual=True, tol=self.tol,
                             max_iter=self.max_iter, random_state=self.seed)
        return SVC(C=self.C, kernel="rbf", gamma=self.gamma_, tol=self.tol,
                   random_state=self.seed)

    def _fit_binary(self, X, y01, sw):
        c = np.ones(len(y01))
        if self.class_weight == "balanced":
            c = balanced_binary_weights(y01)
        if sw is not None:
            c = c * sw
        est = self._binary()
        est.fit(X, y01, sample_weight=c)
        if self.KERNEL == "linear":
            self.n_iter_ = max(self.n_iter_, int(est.n_iter_))
            if est.n_iter_ >= self.max_iter:
                self.converged_ = False
        return est

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        self.K_ = K = _n_classes(y, self.n_classes)
        self.gamma_ = self.gamma_mult / X.shape[1]   # gamma = mult * (1/d)
        self.n_iter_, self.converged_ = 0, True       # liblinear only; RBF leaves these unused
        t0 = time.perf_counter()
        if self.STRATEGY == "ova":
            self.pairs_ = None
            self.estimators_ = [self._fit_binary(X, (y == k).astype(np.int64),
                                                 sw) for k in range(K)]
        else:
            self.pairs_ = [(i, j) for i in range(K) for j in range(i + 1, K)]
            self.estimators_ = []
            for i, j in self.pairs_:
                m = (y == i) | (y == j)
                self.estimators_.append(self._fit_binary(
                    X[m], (y[m] == i).astype(np.int64), None if sw is None else sw[m]))
        self.fit_time_ = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------------ predict
    def raw_decisions(self, X):
        """(n, n_estimators) binary decision values f(x) (OvA: per class; OvO: per pair, >0 = class i)."""
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([e.decision_function(X) for e in self.estimators_])

    def decision_function(self, X):
        F = self.raw_decisions(X)
        if self.STRATEGY == "ova":
            return F
        n, K = F.shape[0], self.K_
        votes = np.zeros((n, K))
        conf = np.zeros((n, K))
        for col, (i, j) in enumerate(self.pairs_):
            f = F[:, col]
            votes[:, i] += f > 0
            votes[:, j] += f <= 0
            conf[:, i] += f
            conf[:, j] -= f
        # Lexicographic: votes first; squash summed confidence into (0, 1) so it only breaks ties.
        return votes + 0.5 * (1.0 + np.tanh(conf)) * (1 - 1e-9)

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1).astype(np.int64)

    def predict_proba(self, X):
        raise AttributeError("SVMs report classification metrics and timing only (proposal §4.4); "
                             "no predict_proba")


class LinearSVMOvA(_DecomposedSVM):
    STRATEGY, KERNEL = "ova", "linear"


class LinearSVMOvO(_DecomposedSVM):
    STRATEGY, KERNEL = "ovo", "linear"


class RBFSVMOvO(_DecomposedSVM):
    STRATEGY, KERNEL = "ovo", "rbf"


class RBFSVMOvA(_DecomposedSVM):
    """Timing-only (Track 1C, H3). Not one of the three benchmark models."""
    STRATEGY, KERNEL = "ova", "rbf"


SVM_MODELS = {
    ("linear_svm", "ova"): LinearSVMOvA,
    ("linear_svm", "ovo"): LinearSVMOvO,
    ("rbf_svm", "ovo"): RBFSVMOvO,
}


def svm_grid(learner: str):
    """Hyperparameter grid for CV tuning (config.SVM_* grids, PROVISIONAL)."""
    if learner == "linear_svm":
        return [{"C": c} for c in config.SVM_C_GRID]
    if learner == "rbf_svm":
        return [{"C": c, "gamma_mult": g}
                for c in config.SVM_RBF_C_GRID for g in config.SVM_RBF_GAMMA_MULT]
    raise ValueError(f"unknown SVM learner {learner!r}")