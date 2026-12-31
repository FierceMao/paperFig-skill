"""Synthetic inputs for early sampling papers, rank tests and LTSSL."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .classic_sampling import DEGREES
from .domain_examples import example
from .semi_tail import RATIOS


def sampling_examples(rng: np.random.Generator) -> dict:
    """Paired folds and fixed coordinates; no named algorithm is trained."""
    size, recall, scatter, budget, risk = [], [], [], [], []
    for fold in range(10):
        base = int(rng.integers(55, 75))
        support = int(rng.integers(24, 28))
        hits = int(rng.binomial(support, 0.52))
        for j, name in enumerate(["SMOTE", "Replicated"]):
            for x in DEGREES:
                shift = (0.55 + j * 0.27) * x / (1 + x / 440)
                nodes = base + int(shift + rng.normal(0, 7)) if x else base
                tp = (
                    rng.binomial(support, 0.52 + (0.19 - 0.05 * j) * (1 - np.exp(-x / 118)))
                    if x
                    else hits
                )
                size.append((name, x, fold, nodes))
                recall.append((name, x, fold, tp, support))
    means = np.array([[0.0, -1.0], [3.0, 4.0], [5.0, -2.0], [8.0, 2.0], [10.0, 4.0]])
    rng.shuffle(means)
    pos = means[np.arange(28) % 5] + rng.normal(0, 0.45, (28, 2))
    neg = means[np.arange(192) % 5] + [1.3, 0.98] + rng.normal(0, 1.4, (192, 2))
    for j, name in enumerate(["Original", "Sampler A", "Sampler B", "Sampler C"]):
        for i, (x, y) in enumerate(np.vstack([neg, pos])):
            scatter.append((name, i, "majority" if i < len(neg) else "minority", x, y))
        if j:
            for k, point in enumerate(rng.choice(pos, len(neg) - len(pos), replace=True)):
                scatter.append(
                    (
                        name,
                        k + len(neg) + len(pos),
                        "synthetic",
                        *(point + rng.normal(0, 0.72 / j, 2)),
                    )
                )
    for ds, ir in enumerate((9.1, 11, 12, 42)):
        for j, name in enumerate(("Meta", "Boost A", "Bag", "Boost B")):
            for step, run in product(range(1, 21 if j == 0 else 10), range(10)):
                n = step * (480 if ds == 1 else 3500) * (1 if not j else 2)
                value = 0.29 + (0.67 - 0.082 * ds - 0.033 * j) * (
                    1 - np.exp(-step / (0.98 + 0.35 * j))
                )
                budget.append(
                    (
                        f"D{ds + 1}",
                        ir,
                        name,
                        n,
                        run,
                        np.clip(value + rng.normal(0, 0.022 + j * 0.004), 0, 1),
                    )
                )
    for j in range(9):
        for i, method in enumerate(("SMOTE", "SMOTE-CV", "KDEO", "KDEO-CV")):
            p = 0.23 + (j % 3) * 0.081 + (i // 2) * 0.008 - 0.012 * (i % 2)
            fn, fp = rng.binomial(400, [1.12 * p, 0.88 * p])
            risk.append((f"Dataset {j + 1}", method, 400 - fn, fn, 400 - fp, fp))
    return {
        "smote_tree": example(size, "method degree fold nodes", "剪枝后节点数的十折模拟记录"),
        "smote_recall": example(
            recall,
            "method degree fold minority_correct minority_total",
            "相同十折的模拟少数类命中数与支持度",
        ),
        "sampler_panels": example(
            scatter,
            "method id role x y",
            "原始训练集含 192 个多数类及 28 个少数类，三个模拟生成方案",
        ),
        "mesa_budget": example(
            budget,
            "dataset ir method instances repeat aucprc",
            "四组模拟的不等长集成预算日志，十次独立重复",
        ),
        "am_risk": example(
            risk, "dataset method tp fn tn fp", "九组模拟均衡验证条件，正负各 400 个样本"
        ),
    }


def recognition_examples(rng: np.random.Generator) -> dict:
    """Paired comparison ranks and classification outcomes on fixed, held-out sets."""
    ranks, splits, grid, path, test = [], [], [], [], []
    for i in range(14):
        scores = rng.normal([0, 0.3, 0.21, 0.39], 0.34)
        for method, rank in zip(
            ("Control", "B", "C", "D"), pd.Series(scores).rank(ascending=False)
        ):
            ranks.append((f"D{i + 1:02d}", method, rank))
    for j, method in enumerate(
        ("Instance-balanced", "Class-balanced", "Square-root", "Progressively-balanced")
    ):
        for h, head in enumerate(("Joint", "NCM", "cRT", "tau-norm")):
            for cls, n in enumerate((900, 230, 170, 101, 100, 45, 32, 20, 19, 11, 6, 3)):
                p = 0.65 - cls * 0.042 + 0.04 * np.sin(j + h) + (0.09 if h >= 2 and n < 20 else 0)
                splits.append((method, head, cls, n, rng.binomial(180, p), 180))
    for n, ir, u in product((1500, 500), (50, 100, 150), (1, 50, 100, 150)):
        for j in range(3):
            y = 0.895 - (1500 - n) / 18000 - ir / 1900 - 0.026 * j - abs(u - 50) / 1900
            if u == 1 and j == 1:
                y -= 0.045
            grid.append((n, ir, u, f"M{j + 1}", y + rng.normal(0, 0.011)))
    for j, name in enumerate(["M1", "M2"]):
        for index, ratio in enumerate(RATIOS):
            p = 0.91 - 0.017 * abs(5 - index) - 0.08 * j * (index > 5)
            for run in range(3):
                path.append(
                    (
                        name,
                        run,
                        max(1, round(ratio)),
                        max(1, round(1 / ratio)),
                        rng.binomial(1000, p) / 1000,
                    )
                )
        for setting, i in product(("uniform", "reversed"), range(1000)):
            true = i // 100
            p = 0.81 + 0.07 * j - (0.19 if setting == "reversed" and true >= 7 else 0)
            pred = true if rng.random() < p else (true + int(rng.integers(1, 10))) % 10
            test.append((setting, name, i, true, pred))
    return {
        "posthoc_pair": example(
            ranks, "dataset method rank", "十四个模拟数据集，秩越小越好，指定 Control 为对照"
        ),
        "head_sampler": example(
            splits,
            "sampler head class train_n correct total",
            "模拟表征采样和分类头，每类测试数 180",
        ),
        "ssl_grid": example(
            grid, "n1 labeled_ir unlabeled_ir method accuracy", "三种模拟模型在均衡测试集上的准确率"
        ),
        "prior_path": example(
            path,
            "method repeat ratio_num ratio_den accuracy",
            "模拟固定有标签样本比 100、改变无标签首末类之比的三次运行",
        ),
        "ssl_test": example(
            test,
            "setting method id truth prediction",
            "模拟十类测试集的 1000 个样本，每个 ID 跨条件一致",
        ),
    }


def classic_examples(seed: int) -> dict:
    """Leave earlier demo CSV files unchanged when extending the gallery."""
    return {
        **sampling_examples(np.random.default_rng(seed + 910)),
        **recognition_examples(np.random.default_rng(seed + 911)),
    }
