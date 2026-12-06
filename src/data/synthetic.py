"""Synthetic Gaussian mixtures (proposal §4.1).

x | y=C_k ~ N(mu_k, sigma^2 I),  y ~ Categorical(pi_1..pi_K).
Class means sit on a regular simplex with pairwise distance Delta_mu, so overlap is set by
the single ratio Delta_mu / sigma.
"""
from dataclasses import dataclass

import numpy as np

from src import config


@dataclass
class Dataset:
    name: str
    X: np.ndarray          # (N, d) float64, unstandardized
    y: np.ndarray          # (N,) int64, labels 0..K-1
    K: int
    meta: dict


def simplex_means(K: int, d: int, delta_mu: float) -> np.ndarray:
    """K points in R^d, every pair at distance delta_mu, centered at the origin."""
    if d < K - 1:
        raise ValueError(f"regular simplex with K={K} needs d >= {K - 1}, got d={d}")
    E = np.eye(K) - 1.0 / K                    # centered one-hot vectors, pairwise dist sqrt(2)
    U, S, _ = np.linalg.svd(E, full_matrices=False)
    coords = U[:, : K - 1] * S[: K - 1]        # exact coordinates in R^(K-1)
    M = np.zeros((K, d))
    M[:, : K - 1] = coords * (delta_mu / np.sqrt(2.0))
    return M


def _rng(seed: int, *tags: int) -> np.random.Generator:
    """Independent stream per (seed, config) so cells never share random numbers."""
    return np.random.default_rng(np.random.SeedSequence([seed, *tags]))


def sample_gmm(priors, delta_over_sigma: float, d: int, n: int, rng: np.random.Generator,
               sigma: float = config.SYN_SIGMA):
    priors = np.asarray(priors, dtype=float)
    priors = priors / priors.sum()
    K = len(priors)
    means = simplex_means(K, d, delta_over_sigma * sigma)
    y = rng.choice(K, size=n, p=priors)
    X = means[y] + sigma * rng.standard_normal((n, d))
    return X, y.astype(np.int64), means


def make_grid_cell(imbalance: str, overlap: str, seed: int) -> Dataset:
    """One cell of the 3x3 imbalance x overlap grid (K=4, d=10, N=2000)."""
    i = list(config.IMBALANCE_LEVELS).index(imbalance)
    j = list(config.OVERLAP_LEVELS).index(overlap)
    rng = _rng(seed, 1, i, j)
    priors = config.IMBALANCE_LEVELS[imbalance]
    ratio = config.OVERLAP_LEVELS[overlap]
    X, y, means = sample_gmm(priors, ratio, config.SYN_D, config.SYN_N, rng)
    return Dataset(
        name=f"syn_{imbalance}_{overlap}", X=X, y=y, K=config.SYN_K,
        meta={"imbalance": imbalance, "overlap": overlap, "priors": priors,
              "delta_over_sigma": ratio, "seed": seed, "means": means},
    )


def make_grid(seed: int):
    """All 9 grid cells for one seed, keyed by (imbalance, overlap)."""
    return {(imb, ovl): make_grid_cell(imb, ovl, seed)
            for imb in config.IMBALANCE_LEVELS for ovl in config.OVERLAP_LEVELS}


def make_2d(seed: int, overlap: str = "medium") -> Dataset:
    """2D, K=3, balanced set for decision-boundary plots."""
    j = list(config.OVERLAP_LEVELS).index(overlap)
    rng = _rng(seed, 2, j)
    priors = np.full(config.SYN2D_K, 1.0 / config.SYN2D_K)
    ratio = config.OVERLAP_LEVELS[overlap]
    X, y, means = sample_gmm(priors, ratio, config.SYN2D_D, config.SYN2D_N, rng)
    return Dataset(name=f"syn2d_{overlap}", X=X, y=y, K=config.SYN2D_K,
                   meta={"overlap": overlap, "delta_over_sigma": ratio, "seed": seed,
                         "means": means})


def make_scaling(K: int, seed: int) -> Dataset:
    """K-scaling set (Track 1C): balanced, medium overlap, d = max(10, K-1)."""
    d = max(config.SYN_D, K - 1)
    rng = _rng(seed, 3, K)
    priors = np.full(K, 1.0 / K)
    ratio = config.OVERLAP_LEVELS[config.SCALING_OVERLAP]
    X, y, means = sample_gmm(priors, ratio, d, config.SCALING_N, rng)
    return Dataset(name=f"syn_scaling_K{K}", X=X, y=y, K=K,
                   meta={"d": d, "delta_over_sigma": ratio, "seed": seed, "means": means})
