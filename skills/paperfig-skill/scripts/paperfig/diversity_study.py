"""Independent SMOTE distance experiments for Sakho et al., Figures 1-3.

Only feature vectors enter this study. No resampled training data, labels or
classifiers are exported. Each repeat uses an independently addressable RNG.
"""

from __future__ import annotations

from math import isqrt

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .data import require
from .diagnostics import RULES

# Plotted abscissas read from the final PDF, not the notebook's short test grid.
RATIO_GRID = (
    50,
    100,
    250,
    500,
    1000,
    2000,
    3000,
    5000,
    6000,
    10000,
    15000,
    20000,
    30000,
    40000,
    50000,
)
REAL_GRID = (25, 50, 125, 250, 375, 500, 625, 793)
DISTANCE_GRID = (50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100)
COLUMNS = ["n", "rule", "repeat", "m", "synthetic_dist", "fresh_dist"]


def neighbors(n: int) -> tuple[int, ...]:
    """Integer truncation, including the authors' floor of one at small sizes."""
    require(n >= 6, "K=5 needs at least six training rows")
    return 5, isqrt(n), max(1, n // 100), max(1, n // 10), max(1, 3 * n // 10), 4 * n // 5


def exact_candidates(
    x: np.ndarray,
    centers: np.ndarray,
    k: int,
    tree: cKDTree,
    rng: np.random.Generator,
    *,
    stable_ties: bool = False,
) -> np.ndarray:
    """Sample from the exact K-neighbor set, excluding the center by row ID.

    For continuous inputs, query only small neighborhoods by tree. Large K
    uses row blocks to avoid an n-by-n index matrix. For observed data, equal
    distances (including duplicate rows) are resolved by input position.
    """
    n = len(x)
    require(1 <= k < n, "Invalid neighbor count")
    slots = rng.integers(k, size=len(centers))
    result = np.empty(len(centers), dtype=np.intp)
    if k <= 64 and not stable_ties:
        candidates = tree.query(x[centers], k=k + 1)[1]
        # Self is present and first almost surely for continuous data.
        if np.array_equal(candidates[:, 0], centers):
            return candidates[np.arange(len(centers)), slots + 1]
    block = max(1, min(len(centers), 2_000_000 // n))
    for start in range(0, len(centers), block):
        take = slice(start, start + block)
        ids = centers[take]
        rows = np.arange(len(ids))
        dist = cdist(x[ids], x, "sqeuclidean")
        dist[rows, ids] = np.inf
        if stable_ties:
            order = np.argsort(dist, axis=1, kind="stable")
        else:
            order = np.argpartition(dist, kth=k - 1, axis=1)
        result[take] = order[rows, slots[take]]
    return result


def trial(
    x: np.ndarray,
    fresh: np.ndarray,
    repeat: int,
    rng: np.random.Generator,
    *,
    observed: bool = False,
) -> list[tuple]:
    """Use the same independent reference for the six strategies in one trial."""
    n, m = len(x), len(fresh)
    tree = cKDTree(x)
    baseline = float(tree.query(fresh)[0].mean())
    require(baseline > 0, "Reference mean must be positive")
    rows = []
    for rule, k in zip(RULES, neighbors(n)):
        centers = rng.integers(n, size=m)
        peers = exact_candidates(x, centers, k, tree, rng, stable_ties=observed)
        z = x[centers] + rng.random((m, 1)) * (x[peers] - x[centers])
        rows.append((n, rule, repeat, m, float(tree.query(z)[0].mean()), baseline))
    return rows


def uniform_task(args: tuple[int, int, int, int]) -> list[tuple]:
    """Simulate one indexed repeat using 1,000 independent reference samples."""
    seed, n, repeat, dim = args
    rng = np.random.default_rng([seed, n, repeat, dim])
    return trial(rng.uniform(-3, 3, (n, dim)), rng.uniform(-3, 3, (1000, dim)), repeat, rng)


def phoneme_trial(positive: np.ndarray, seed: int, n: int, repeat: int) -> list[tuple]:
    """Sample 2n distinct row indices and split into disjoint n-row halves."""
    require(len(positive) >= 2 * n, "Not enough distinct minority rows")
    rng = np.random.default_rng([seed, n, repeat, 5])
    ids = rng.choice(len(positive), size=2 * n, replace=False)
    return trial(positive[ids[:n]], positive[ids[n:]], repeat, rng, observed=True)
