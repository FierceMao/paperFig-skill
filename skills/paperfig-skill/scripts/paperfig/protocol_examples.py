"""Reproducible, non-empirical tables for protocol-specific measurements."""

from __future__ import annotations

from itertools import product

import numpy as np

from .domain_examples import example
from .group_trajectories import ADJUSTMENTS, REGULARIZATION
from .pu_trials import META_METHODS, PLAIN_METHODS


def _client_examples(rng: np.random.Generator) -> dict:
    """Assign equal per-class totals via shards or Dirichlet proportions."""
    rows, scores = [], []
    shards = np.zeros((5, 10), int)
    for client, label in enumerate(rng.permutation(np.repeat(np.arange(10), 2))):
        shards[client // 4, label] += 2500
    skew = np.column_stack([rng.multinomial(5000, rng.dirichlet([0.5] * 5)) for _ in range(10)])
    for name, matrix in [("quantity", shards), ("distribution", skew)]:
        rows.extend((name, c, k, int(v)) for (c, k), v in np.ndenumerate(matrix))
    for j, name in enumerate(["FedAvg", "Ours"]):
        for label in range(10):
            for client in range(5):
                p = np.clip(
                    0.12 + 0.31 * j + 0.31 * skew[client, label] / 5000 + rng.uniform(-0.11, 0.15),
                    0,
                    1,
                )
                scores.append(("before", name, str(client), label, rng.binomial(1000, p), 1000))
            probability = np.clip(0.48 + 0.19 * j + 0.24 * np.sin(label * 1.5), 0.04, 0.99)
            scores.append(("after", name, "global", label, rng.binomial(1000, probability), 1000))
    return {
        "client_counts": example(
            rows, "partition client label count", "5 个模拟客户端的两种标签划分"
        ),
        "aggregate_accuracy": example(
            scores,
            "stage method client label correct test_n",
            "模拟本地与全局预测的逐类正确数；未训练联邦模型",
        ),
    }


def _group_examples(rng: np.random.Generator) -> dict:
    """Keep sample sizes and partition IDs stable across training logs."""
    result = {}
    for kind, settings, groups in [
        (
            "group_penalty",
            REGULARIZATION,
            ["Dark hair, female", "Dark hair, male", "Blond, female", "Blond, male"],
        ),
        (
            "group_adjustment",
            ADJUSTMENTS,
            ["Landbird, land", "Landbird, water", "Waterbird, land", "Waterbird, water"],
        ),
    ]:
        rows = []
        for i, setting in enumerate(settings):
            for j, group in enumerate(groups):
                if kind == "group_penalty":
                    end = (
                        [0.97, 0.94, 0.86, 0.39],
                        [0.98, 0.96, 0.88, 0.48],
                        [0.96, 0.93, 0.88, 0.36],
                        [0.92, 0.92, 0.88, 0.84],
                    )[i][j]
                    fit = [0.999, 0.998, 0.52, 0.91][i] if j == 3 else 0.986
                    rate = 0.05 if j == 3 else 0.22
                    start = 0.12 if j == 3 else 0.72
                else:
                    end = (
                        [0.96, 0.915, 0.815, 0.91],
                        [0.944, 0.92, 0.868, 0.92],
                        [0.91, 0.93, 0.91, 0.91],
                        [0.83, 0.95, 0.949, 0.87],
                    )[i][j]
                    fit, rate, start = min(end + 0.07 + 0.05 * (j == 2), 0.998), 0.15, 0.72
                for phase in ("train", "validation"):
                    size = ([8000, 6500, 2620, 540] if phase == "train" else [2100, 900, 460, 170])[
                        j
                    ]
                    target = fit if phase == "train" else end
                    for step in range(1, 101):
                        p = target + (start - target) * np.exp(-step * rate)
                        rows.append((setting, group, phase, step, rng.binomial(size, p), size))
        result[kind] = example(
            rows,
            "setting group partition step correct support",
            "四个交叉子群的模拟计数，训练与验证分开记录",
        )
    return result


def _pu_examples(rng: np.random.Generator) -> dict:
    """Simulate held-out confusion counts rather than bands from a single run."""
    result = {}
    for kind, schemes in (("pu_f1", PLAIN_METHODS), ("pu_meta_f1", META_METHODS)):
        rows = []
        for k, label in enumerate(["airplane", "automobile", "truck"]):
            for j, method in enumerate(schemes):
                for trial in range(10):
                    epoch = np.arange(1, 201)
                    start = [0, 42, 75, 8, 35][j] + rng.uniform(-12, 12)
                    growth = 1 / (1 + np.exp(-(epoch - start) / 9))
                    tpr = np.clip(
                        (0.61 + 0.044 * k - 0.056 * j + rng.normal(0, 0.046)) * growth, 0, 1
                    )
                    fpr = np.clip(
                        (0.043 + 0.005 * j + rng.normal(0, 0.009)) * (0.84 + 0.16 * growth), 0, 1
                    )
                    tp, fp = rng.binomial(1000, tpr), rng.binomial(9000, fpr)
                    rows.extend(
                        (label, method, trial, t, p, q, 1000 - p, 10000)
                        for t, p, q in zip(epoch, tp, fp)
                    )
        result[kind] = example(
            rows,
            "positive method trial epoch tp fp fn test_n",
            "三个单正类任务，各十次模拟 PU 试验，200 轮",
        )
    return result


def protocol_examples(seed: int) -> dict:
    """Use independent demo streams and share the same count table across rule plots."""
    rng = np.random.default_rng(seed + 537)
    result = _client_examples(rng)
    result.update(_group_examples(rng))
    result.update(_pu_examples(rng))
    rows = []
    for fold, size in product(range(10), [0, 1, 2, 3, 4, 8, 12, 16, 88, 90, 102, 195]):
        count = int(rng.integers(0, 4)) if size < 20 else int(size // 10)
        err = int(rng.binomial(count, 0.43 / (1 + size / 5)))
        rows.append((fold, f"L{size:03}", size, count, err))
    for kind in ("disjunct_bins", "error_concentration"):
        result[kind] = example(
            rows, "fold rule train_correct test_n errors", "十个模拟留出折的互斥叶子覆盖与测试误差"
        )
    return result
