"""Synthetic federated partitions and paired acquisitions, without image records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .fal_compare import METHODS, SELECTORS
from .fal_statistics import GROUPS

FRACTIONS = np.arange(1, 10) / 20
ALPHAS = (0.1, 100)
RATIOS = (1, 20)


def _train_counts(rng: np.random.Generator) -> pd.DataFrame:
    """Hold category totals fixed when reallocating this demonstration."""
    rows = []
    for rho in RATIOS:
        for alpha in ALPHAS:
            for k, n in enumerate(np.rint(3600 * (1 / rho) ** (np.arange(10) / 9)).astype(int)):
                probability = rng.dirichlet(np.full(10, alpha))
                split = (
                    rng.multinomial(n - 10, probability) + 1
                    if alpha > 1
                    else rng.multinomial(n, probability)
                )
                rows.extend((alpha, rho, j, k, value) for j, value in enumerate(split))
    return pd.DataFrame(rows, columns="alpha rho client label count".split())


def _paired(rng: np.random.Generator) -> tuple:
    """Share the initial random sample and initial accuracy inside a seed."""
    metrics = []
    counts = []
    for a in ALPHAS:
        for r in RATIOS:
            base = 0.58 - 0.14 * (r > 1) + 0.04 * (a > 1)
            for seed in range(1, 6):
                start = base + rng.normal(0, 0.011)
                p = np.array([0.30, 0.4, 0.30]) if r == 1 else np.array([0.65, 0.28, 0.07])
                init = rng.multinomial(500, p)
                for s in SELECTORS:
                    lift = (
                        (0.03 if s == "G" else -0.004)
                        if r > 1 and a > 1
                        else (0.02 if s == "L" else 0.0)
                    )
                    share = (
                        np.array([0.33 - lift * 2.5, 0.42 + lift, 0.25 + 1.5 * lift])
                        if r == 1
                        else np.array([0.60 - lift * 2.5, 0.30 + lift, 0.10 + lift * 1.5])
                    )
                    effect = rng.normal(0, 0.006)
                    for j, f in enumerate(FRACTIONS):
                        n = init if not j else rng.multinomial(500, share)
                        counts.extend(
                            (a, r, s, seed, j + 1, g, "additions", k) for g, k in zip(GROUPS, n)
                        )
                        for method in ("Entropy", "Coreset"):
                            gain = lift if method == "Entropy" else 0.013 * (s == "G")
                            value = (
                                start
                                if not j
                                else start
                                + (0.16 + gain + effect) * (1 - np.exp(-0.32 * j))
                                + rng.normal(0, 0.004)
                            )
                            metrics.append((a, r, method, s, seed, f, value))
    return (
        pd.DataFrame(metrics, columns="alpha rho strategy selector seed fraction accuracy".split()),
        pd.DataFrame(counts, columns="alpha rho selector seed cycle group basis value".split()),
    )


def _benchmark(rng: np.random.Generator, axis: str, levels: list) -> pd.DataFrame:
    """Common methods appear once in data and twice in the plot."""
    rows = []
    for i, level in enumerate(levels):
        for a in ALPHAS:
            start = [0.74, 0.4, 0.12][i] if axis == "dataset" else 0.39 - 0.025 * i
            start += 0.03 * (a > 1)
            for seed in range(1, 6):
                init = start + rng.normal(0, 0.007)
                for j, method in enumerate(METHODS):
                    if axis != "dataset" and method in ("Margin", "LC"):
                        continue
                    for s in ("shared",) if j < 4 or j == 11 else SELECTORS:
                        gain = 0.16 + 0.019 * np.cos(j * 0.6) + rng.normal(0, 0.011)
                        gain += 0.008 * (s == "L") * (1 if a < 1 else -1)
                        if start > 0.7:
                            gain *= 0.60
                        for k, f in enumerate(FRACTIONS):
                            y = (
                                init
                                if k == 0
                                else init + gain * (1 - np.exp(-0.24 * k)) + rng.normal(0, 0.005)
                            )
                            rows.append((a, 20, level, method, s, seed, f, y))
    return pd.DataFrame(
        rows, columns=("alpha rho " + axis + " method selector seed fraction accuracy").split()
    )


def fal_examples(seed: int) -> dict:
    """Generate three acquisition and three benchmark examples independently of author data."""
    rng = np.random.default_rng(seed + 311)
    metrics, counts = _paired(rng)
    result = {
        "fal_selectors": (metrics, "模拟五次配对运行，首轮共用随机初始集；比较两种查询器"),
        "fal_groups": (
            counts,
            "模拟按固定三组记录的每轮新增标签，含共用随机初始集；每次运行先算累计比例",
        ),
        "fal_clients": (_train_counts(rng), "固定全局类别总数的模拟划分，不代表作者数据或具体设备"),
    }
    for key, axis, levels in [
        ("fal_benchmark", "dataset", ["Set A", "Set B", "Set C"]),
        ("fal_optimizer", "optimizer", ["FedProx", "SCAFFOLD"]),
        ("fal_population", "clients", [5, 20]),
    ]:
        result[key] = (
            _benchmark(rng, axis, levels),
            "模拟五次测试准确率；方法名仅用于区分版式，不评价论文方法",
        )
    return result
