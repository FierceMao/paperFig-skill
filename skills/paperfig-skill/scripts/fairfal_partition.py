"""Optional count-level check of the pinned FairFAL client allocation."""

from __future__ import annotations

import numpy as np

from paperfig.data import require


def allocate(q: np.ndarray, alpha: float, *, warmup: bool = True) -> np.ndarray:
    """Independently replay the class margins and client quotas of the CIFAR-10 panel.

    No CIFAR images or labels are used. Each training transform consumes one
    uniform draw when data_simulator counts labels through the augmented dataset.
    """
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Optional --replay requires torch on CPU") from exc
    require(
        q.shape == (10,) and np.issubdtype(q.dtype, np.integer) and (q > 0).all(),
        "Expected 10 positive counts",
    )
    require(alpha in (0.1, 100.0), "Use the CIFAR-10 heterogeneity settings")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        if warmup:
            torch.rand(int(q.sum()), device="cpu")
        law = torch.distributions.Dirichlet(
            torch.full((10,), alpha, dtype=torch.float32, device="cpu")
        )
        weights = torch.stack([law.sample() for _ in range(10)])
    # Alternating row/column normalization precedes integer apportionment.
    for _ in range(5):
        for dim in (1, 0):
            weights /= weights.sum(dim=dim, keepdim=True) + 1e-12
    x = np.zeros((10, 10), int)
    for j, col in enumerate(weights.T):
        quota = (col / (col.sum() + 1e-12) * int(q[j])).numpy()
        x[:, j] = np.floor(quota).astype(int)
        rem = q[j] - x[:, j].sum()
        x[np.argsort(x[:, j] - quota)[:rem], j] += 1
    clients = np.arange(10)
    capacity = q.sum() // 10 + (clients < q.sum() % 10)
    d = capacity - x.sum(axis=1)
    while d.any():
        before = int(np.abs(d).sum())
        over = sorted(np.where(d < 0)[0], key=d.__getitem__)
        need = sorted(np.where(d > 0)[0], key=lambda a: -d[a])
        for j in range(10):
            for b in need:
                donors = sorted(over, key=lambda a: -min(-d[a], x[a, j]))
                for a in donors:
                    moved = min(-d[a], x[a, j], d[b])
                    x[a, j] -= moved
                    x[b, j] += moved
                    d[a] += moved
                    d[b] -= moved
                    if not d[b]:
                        break
        require(int(np.abs(d).sum()) < before, "Unable to balance client margins")
    require(
        np.array_equal(x.sum(axis=0), q) and np.array_equal(x.sum(axis=1), capacity),
        "Wrong margins",
    )
    return x
