"""Deterministic demo inputs for annotation and optimization protocols."""

from __future__ import annotations

from itertools import product

import numpy as np

from .active_queries import BUDGETS, GALAXY_TASKS, NOISE, ONE_RUN
from .domain_examples import example
from .optimization import OBJECTIVES, PREVALENCES, PROCEDURES
from .self_paced import COVARIANCE

METHODS = [
    "Random",
    "SIMILAR (FLQMI)",
    "BAIT",
    "BADGE",
    "Most Likely Positive",
    "Cluster Margin",
    "BASE",
    "Confidence Sampling",
    "GALAXY",
]


def _query_examples(rng: np.random.Generator) -> dict:
    """Use simulated per-class outcomes and non-overlapping acquisition batches."""
    pool, queries, noisy, bins = [], [], [], []
    for name, n_classes in GALAXY_TASKS.items():
        for j, method in enumerate(METHODS):
            for run in range(1 if method in ONE_RUN else 4):
                offset = rng.normal(0, 0.02)
                for budget in BUDGETS:
                    gain = 1 - np.exp(-budget / (1350 - j * 70))
                    for label in range(n_classes):
                        base = label == n_classes - 1
                        n = 40000 if base else (500 if n_classes > 3 else 5000)
                        p = 0.97 - 0.06 * gain if base else (0.49 + 0.03 * j) * gain + offset
                        p = p if n_classes != 10 or base else p * 0.42
                        pool.append(
                            (
                                name,
                                method,
                                run,
                                budget,
                                label,
                                n,
                                rng.binomial(n, np.clip(p, 0.001, 0.999)),
                            )
                        )
                    if name == "CIFAR-10":
                        q = [0.2, 0.51, 0.27, 0.34, 0.49, 0.39, 0.35, 0.33, 0.43][j]
                        queries.append((method, run, budget, rng.binomial(100, q)))
    for noise in NOISE:
        for j, name in enumerate(
            ["Random", "SIMILAR (FLQMI)", "BADGE", "Confidence Sampling", "GALAXY", "DIRECT"]
        ):
            for run in range(4):
                offset = rng.normal(0, 0.047)
                for budget, label in product(range(100, 5001, 100), range(2)):
                    n = 49500 if label == 1 else 500
                    p = (
                        0.98 - noise * 0.7
                        if label == 1
                        else (
                            (0.71 - 2.3 * noise + 0.039 * j)
                            * (1 - np.exp(-budget / (1800 - 150 * j)))
                            + offset
                        )
                    )
                    noisy.append(
                        (noise, name, run, budget, label, n, rng.binomial(n, np.clip(p, 0.0, 1.0)))
                    )
    for j, name in enumerate(["DIRECT", "Margin Sampling", "Random Sampling"]):
        for k in range(1000):
            n = int(1280 * np.exp(-0.00545 * k))
            p = 0.813 - (0.23 + 0.045 * j) * (k / 1000) ** 1.37 + 0.034 * np.cos(k * 0.02)
            bins.append((name, k, n, rng.binomial(50, p), 50))
    return {
        "query_accuracy": example(
            pool,
            "scenario method run budget label support correct",
            "三个模拟样本池的逐类正确数，含单次运行方法",
        ),
        "query_yield": example(
            queries, "method run budget added_in", "每批 100 个标注的模拟获取日志"
        ),
        "query_noise": example(
            noisy,
            "noise method run budget label support correct",
            "三个标注噪声水平的双类查询实验，四次模拟试验",
        ),
        "query_tail": example(
            bins,
            "method class_index train_n correct total",
            "1000 个模拟类别，按训练频次每百类划分",
        ),
    }


def _ensemble_examples(rng: np.random.Generator) -> dict:
    """Build minority-free majority masks, not an implementation of SPE training."""
    bins = np.repeat(np.arange(10), [10500, 1418, 615, 416, 245, 175, 161, 205, 391, 673])
    hardness = (bins + rng.uniform(0.002, 0.998, len(bins))) / 10
    masks = []
    for alpha in (0, 0.1, np.inf):
        h = np.bincount(bins, weights=hardness) / np.bincount(bins)
        w = np.ones_like(h) if np.isinf(alpha) else 1 / (h + alpha)
        n = np.floor(w * 800 / w.sum()).astype(int)
        n[0] += 800 - n.sum()
        selected = np.zeros(len(bins), int)
        for k, size in enumerate(n):
            selected[rng.choice(np.flatnonzero(bins == k), size, replace=False)] = 1
        masks.append(selected)
    rows = list(zip(range(len(bins)), hardness, *masks))
    curves = []
    for i, cov in enumerate(COVARIANCE):
        for name, step in product(["SPE", "Cascade"], range(1, 101)):
            high = [0.94, 0.61, 0.37][i]
            value = high * (1 - 0.32 * np.exp(-step / 8))
            if name == "Cascade":
                value -= high * (0.055 + 0.032 * i) * step / 60
            curves.append((cov, name, step, value + rng.normal(0, 0.0025), 10000, 100))
    return {
        "hardness_bins": example(
            rows,
            "id hardness alpha0 alpha01 alpha_inf",
            "同一多数类模拟难度向量，三组等预算的入选标记",
        ),
        "overlap_auc": example(
            curves,
            "cov method iteration aucprc majority_n minority_n",
            "固定样本数的三种模拟重叠程度，测试 AUCPRC 日志",
        ),
    }


def acquisition_examples(seed: int) -> dict:
    """Create fully crossed stage, objective, group and independent-draw designs."""
    rng = np.random.default_rng(seed + 723)
    result = _query_examples(rng)
    result.update(_ensemble_examples(rng))
    paths, gradients = [], []
    for method, n in PROCEDURES.items():
        for group, draw in product(PREVALENCES, range(20)):
            start = 0.85 + rng.normal(0, 0.034 if group == "low" else 0.012)
            for goal in OBJECTIVES:
                noise = 0.0
                for step in range(n):
                    x = step / n
                    if method == "mistake":
                        delta = (
                            0.017 if goal == "AUROC" else (0.028 if group == "high" else 0.0)
                        ) * x
                    else:
                        delta = (
                            0.12 if goal == "AUROC" else (0.084 if group == "high" else -0.064)
                        ) * np.sqrt(x)
                    if step:
                        noise += rng.normal(0, 0.004 if method == "permutation" else 0.00026)
                    paths.append(
                        (method, goal, group, draw, step, np.clip(start + delta + noise, 0, 1))
                    )
    new_n = [370, 1060, 160, 51, 27, 604, 76, 50, 146, 52, 332, 90, 63, 461, 899]
    for task in (1, 2, 3):
        for idx in range(1, task * 5 + 1):
            old = idx <= (task - 1) * 5
            count = 20 if old else new_n[idx - 1]
            base = 0.027 if old else 0.022 + 0.16 * count / 1060
            for obs in range(12):
                gradients.append((task, idx, obs, count, max(0, rng.normal(base, 0.013))))
    result.update(
        {
            "metric_paths": example(
                paths,
                "procedure objective prevalence draw step auroc",
                "20 个随机模拟数据集、两个子群及两个目标的组内 AUROC 轨迹",
            ),
            "replay_gradients": example(
                gradients,
                "task class_index observation train_n grad_l2",
                "三次类别增量阶段末的模拟梯度范数与训练计数",
            ),
        }
    )
    return result
