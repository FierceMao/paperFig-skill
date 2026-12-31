"""Original, deterministic teaching examples for the two sampling studies."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import numpy as np
import pandas as pd

from .domain_examples import example
from .neighborhood import CLASSIFIERS, COMBINED, METRICS, TYPES
from .sampling_budget import BUDGETS, SHARES, SWEEPS


def local_examples(seed: int) -> dict:
    """Construct four scenarios differing in local group size, not just global IR."""
    rng = np.random.default_rng(seed + 730)
    rows = []
    for t, (name, group_size) in enumerate(zip(TYPES, (6, 3, 2, 1))):
        # Small groups of blue points sit on the same curved support as the red cloud.
        x = rng.uniform(-3, 3, size=580)
        y = np.sin(x * (1.4 + t * 0.25)) + rng.choice([-1, 1], len(x)) * 1.2
        cloud = np.column_stack([x, y]) + rng.normal(0, (0.13, 0.27 + t * 0.055), (len(x), 2))
        nodes = cloud[rng.choice(len(x), 60 // group_size, replace=False)]
        minor = np.repeat(nodes, group_size, axis=0) + rng.normal(0, 0.014, (60, 2))
        for i, (a, b) in enumerate(np.vstack([cloud, minor])):
            role = "majority" if i < len(cloud) else "minority"
            rows.append((name, f"Set-{t + 1}", "xy", i, role, a, b, ""))
    return {
        "minority_types": example(
            rows,
            "panel dataset space id role x y same5",
            "四个模拟二维训练集，每组 580 个多数类、60 个少数类样本；基于原始二维欧氏距离",
        ),
    }


def _trial_scores(rng: np.random.Generator) -> dict:
    """Make complete paired outer-fold results and training-only profile summaries."""
    methods = [
        "RBU",
        "RUS",
        "AKNN",
        "CC",
        "CNN",
        "ENN",
        "IHT",
        "NCL",
        "NM",
        "OSS",
        "RENN",
        "TL",
        "ROS",
        "SMOTE",
        "Bord",
        "RBO",
        "SMOTE+TL",
        "SMOTE+ENN",
    ]
    rows = []
    for dataset in range(30):
        profile = rng.dirichlet([0.79, 1.55, 0.84, 0.85])
        for c, clf in enumerate(CLASSIFIERS):
            for j, metric in enumerate(COMBINED):
                center = rng.uniform(0.39, 0.74)
                shift = (profile[-1] - profile[0]) * (0.12 + 0.04 * j) * (-1 if clf == "NB" else 1)
                base = center + rng.normal(0, 0.042, (10, 1))
                expected = rng.normal(0, 0.032, len(methods))
                expected[0] = 0.023 + shift
                scores = np.clip(base + expected + rng.normal(0, 0.04, (10, len(methods))), 0, 1)
                if (dataset + c + j) % 3 == 0:
                    scores[:, (dataset + j) % 17 + 1] = scores[:, 0]
                for fold, values in enumerate(scores):
                    rows.extend(
                        (f"D{dataset:02d}", clf, method, fold, metric, v, "train", *(profile * 100))
                        for method, v in zip(methods, values)
                    )
    fields = "dataset classifier method fold metric value"
    table = pd.DataFrame(rows, columns=(fields + " scope " + " ".join(TYPES)).split())
    return {
        "type_ranks": (
            table,
            "30 个模拟数据集、18 种方法、4 种分类器，随机生成的训练类型占比与外层得分",
        ),
        "nb_outcomes": (
            table.loc[table.classifier == "NB", fields.split()].copy(),
            "30 个模拟数据集、18 种方法，NB 五次二折的模拟结果",
        ),
    }


def budget_examples(seed: int) -> dict:
    """Provide true grid locations with synthetic scores, without borrowing paper results."""
    rng = np.random.default_rng(seed + 840)
    data = []
    for dataset in range(20):
        deviation = rng.normal(0, 0.13, len(METRICS))
        for name, values in SWEEPS.items():
            for index, setting in enumerate(values):
                t = index / (len(values) - 1)
                for i, classifier in enumerate(CLASSIFIERS):
                    changes = (
                        np.array([-0.18, 0.3, -0.07, 0.07, 0.13]) * (0.2 * t + 0.8 * t * t)
                        if name == "ratio"
                        else np.array([0.05, -0.07, -0.05, -0.065, -0.04]) * t
                    )
                    average = (
                        np.array([0.43, 0.52, 0.4, 0.68, 0.59])
                        + deviation
                        + changes
                        + 0.047 * np.sin(i * 2)
                    )
                    observations = np.clip(rng.normal(average, 0.09, (10, 5)), 0, 1)
                    data.extend(
                        (
                            f"P{dataset:02d}",
                            classifier,
                            k,
                            name,
                            setting,
                            metric,
                            observations[k, m],
                        )
                        for k, (m, metric) in product(range(10), enumerate(METRICS))
                    )
    size_curves = []
    for budget in BUDGETS:
        ratio = float(Fraction(budget))
        for share in sorted((*SHARES, 23.9)):
            error = 15.2 + 6.4 * (1 - ratio**0.47) + 0.0048 * (share - 15) ** 2 + rng.normal(0, 0.1)
            auc = (
                0.62
                + 0.24 * (ratio**0.19)
                - 0.165 * (1 - ratio**0.25 + 0.2) * ((share - 72) / 75) ** 2
            )
            size_curves.append((budget, share, 23.9, error, auc + rng.normal(0, 0.002)))
    return {
        **local_examples(seed),
        **_trial_scores(rng),
        "rbu_sweep": example(
            data,
            "dataset classifier fold sweep setting metric value",
            "20 个模拟预实验数据集，分别固定六个核宽度或六个欠采样比例；模拟折次得分",
        ),
        "budget_prior": example(
            size_curves,
            "budget minority_pct natural_pct error_pct auc",
            "按 Adult 网格构造的模拟训练比例实验，固定测试集自然少数类占比为 23.9%",
        ),
    }
