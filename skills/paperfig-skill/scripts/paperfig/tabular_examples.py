"""Synthetic, paired tables for the tabular comparison and resampling recipes."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .climb import BRANCHES, FACTORS
from .domain_examples import example
from .rb_scores import CLASSIFIERS, LEVELS, METHODS, METRICS
from .rb_space import REGIONS, SAMPLERS, WIDTHS


def _climb(rng: np.random.Generator) -> dict:
    """Simulate matched algorithms, not an extraction of the publication scores."""
    inventory, robust, costs = [], [], []
    for i in range(73):
        ratio = 2.2 * np.exp((i / 72) ** 1.9 * 4.15)
        n = int(10 ** rng.uniform(2.63, 5.38))
        inventory.append(
            (
                f"Data {i + 1}",
                n,
                int(10 ** rng.uniform(0.65, 2.12)),
                ratio,
                "Multiclass" if i % 6 == 2 else "Binary",
            )
        )
    all_methods = [("Base", ["Base"]), *BRANCHES.items()]
    for i in range(16):
        name = f"Task {i + 1}"
        group = i // 4
        ir = [3.0, 5.0, 12.0, 50.0][group]
        perf = rng.uniform(0.47, 0.6) - 0.043 * group
        for j, (family, methods) in enumerate(all_methods):
            for k, m in enumerate(methods):
                baseline = (
                    perf + [0.0, -0.03, 0.01, 0.023, 0.078, 0.048, 0.024][j] + 0.016 * np.cos(k + j)
                )
                for index, (factor, (_, levels)) in enumerate(FACTORS.items()):
                    slope = (0.365, 0.185, 0.056)[index] * (0.62 + 0.4 * np.sin(j + k) ** 2)
                    for u, level in enumerate(levels):
                        y = baseline - slope * u / (len(levels) - 1)
                        robust.append(
                            (
                                name,
                                family,
                                m,
                                factor,
                                level,
                                np.clip(y + rng.normal(0, 0.015) if u else y, 0, 1),
                            )
                        )
                seconds = (
                    (group + 1)
                    * (0.8 + [0, 1.4, 2, 5, 8, 19, 13][j] * (1 + 0.27 * k))
                    * rng.uniform(0.68, 1.2)
                )
                f1 = np.clip(0.37 + 0.65 * baseline + rng.normal(0, 0.025), 0, 1)
                bac = np.clip(
                    0.38 + 0.69 * baseline + 0.035 * np.sin(j) + rng.normal(0, 0.022), 0, 1
                )
                costs.append((name, ir, m, family, seconds, f1, bac))
    return {
        "climb_inventory": example(
            inventory,
            "dataset samples features ir target",
            "73 个模拟表格数据集，特征数为编码后维度",
        ),
        "climb_robust": example(
            robust,
            "dataset family method factor level auprc",
            "16 个模拟任务，分别控制三个因素；不使用论文实测值",
        ),
        "climb_fone_time": example(
            [r[:-1] for r in costs],
            "dataset ir method family seconds macro_f1",
            "16 个模拟任务，固定机器，按数据集汇总训练秒数与测试集 Macro-F1",
        ),
        "climb_bac_time": example(
            [(*r[:5], r[-1]) for r in costs],
            "dataset ir method family seconds bac",
            "同一组模拟任务与方法，按数据集汇总训练秒数与测试集平衡准确率",
        ),
    }


def _scores(rng: np.random.Generator) -> dict:
    """Derive every synthetic metric from the same confusion counts."""
    radar, sweep = [], []
    for i in range(6):
        for fold in range(10):
            n_pos, n_neg = 50 + i * 5, 650 - i * 49
            for j, clf in enumerate(CLASSIFIERS):
                for k, level in enumerate([*METHODS, *LEVELS]):
                    if k < len(METHODS):
                        recall = [0.37, 0.60, 0.55, 0.49, 0.59, 0.69, 0.81][k]
                        tnr = [0.974, 0.92, 0.932, 0.95, 0.92, 0.88, 0.84][k]
                        rows = radar
                    else:
                        step = k - len(METHODS)
                        recall = 0.5 + 0.055 * step
                        tnr = 0.945 - 0.007 * step**1.96
                        rows = sweep
                    tp = rng.binomial(
                        n_pos, np.clip(recall + 0.07 * np.sin(i + j * 1.2), 0.01, 0.99)
                    )
                    tn = rng.binomial(
                        n_neg, np.clip(tnr + 0.024 * np.cos(i * 0.5 + j), 0.01, 0.999)
                    )
                    p = tp / max(tp + n_neg - tn, 1)
                    r, s = tp / n_pos, tn / n_neg
                    scores = [
                        p,
                        r,
                        s,
                        (r + s) / 2,
                        2 * tp / (n_pos + tp + n_neg - tn),
                        np.sqrt(r * s),
                    ]
                    rows.extend(
                        (f"Data {i + 1}", fold, clf, level, m, v) for m, v in zip(METRICS, scores)
                    )
    context = "6 个模拟数据集，5 次二折的硬预测混淆计数，非原文结果"
    return {
        "rb_radar": example(radar, "dataset fold classifier method metric value", context),
        "rb_energy": example(sweep, "dataset fold classifier energy metric value", context),
    }


def _clean(major: np.ndarray, minor: np.ndarray, energy: float) -> tuple:
    """Solve the piecewise linear radial cost for a nondegenerate demo cloud."""
    distances = cdist(minor, major)
    sorted_d = np.sort(distances, axis=1)
    spent = np.cumsum(np.diff(sorted_d, prepend=0.0, axis=1) * np.arange(1, len(major) + 1), axis=1)
    count = (spent < energy).sum(axis=1)
    rows = np.arange(len(minor))
    radii = (
        energy + np.cumsum(np.column_stack([np.zeros(len(minor)), sorted_d]), axis=1)[rows, count]
    ) / (1 + count)
    displacement = np.maximum(radii[:, None] / distances - 1, 0)
    moved = major + np.sum(
        displacement[:, :, None] * (major[None, :, :] - minor[:, None, :]), axis=0
    )
    return radii, moved


def _sample(
    rng: np.random.Generator,
    minor: np.ndarray,
    radii: np.ndarray,
    n: int,
    region: str,
    gamma: float,
) -> np.ndarray:
    """Illustrate candidate restrictions; use author-code rounding and seed fallback."""
    budget = np.rint(n / radii / np.sum(1 / radii)).astype(int)
    result = []
    for seed, radius, count in zip(minor, radii, budget):
        directions = rng.uniform(-1, 1, (count if region == "LEH" else 100, 2))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        points = seed + radius * directions * rng.random((len(directions), 1))
        if region != "LEH":
            scores = np.exp(-cdist(np.vstack([seed, points]), minor, "sqeuclidean") / gamma**2).sum(
                axis=1
            )
            lo, hi = scores[0] + 0.33 * (np.array([scores.min(), scores.max()]) - scores[0])
            labels = np.where(scores[1:] <= lo, "L", np.where(scores[1:] >= hi, "H", "E"))
            choices = np.vstack([seed, points[labels == region]])
            points = choices[rng.choice(len(choices), count, replace=count > len(choices))]
        result.extend(points)
    return np.array(result)


def _rbo(rng: np.random.Generator, major: np.ndarray, minor: np.ndarray, n: int) -> np.ndarray:
    """Use the local 25-neighbor absolute-potential descent of the RBO panel."""
    cloud = np.vstack([minor, major])
    signs = np.r_[-np.ones(len(minor)), np.ones(len(major))]
    nearest = cdist(minor, cloud).argsort(axis=1)[:, :26]
    steps = 0.001 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    draws = []
    for i in rng.integers(0, len(minor), n):
        idx = nearest[i]
        position = minor[i].copy()

        def score(point):
            d2 = np.sum((cloud[idx] - point) ** 2, axis=1)
            return abs(np.exp(-d2 / 0.1**2) @ signs[idx])

        value = score(position)
        directions = list(rng.permutation(4))
        for _ in range(100):
            if not directions:
                break
            move = directions.pop()
            candidate = position + steps[move]
            trial = score(candidate)
            if trial < value:
                position, value = candidate, trial
                directions = [k for k in rng.permutation(4) if k != (move ^ 1)]
        draws.append(position)
    return np.array(draws)


def _spatial(rng: np.random.Generator) -> dict:
    """Use explicit illustrative coordinates, not fitted models or author data."""
    major = np.vstack(
        [rng.normal(c, 0.085, (87, 2)) for c in [[0.27, 0.37], [0.51, 0.72], [0.72, 0.3]]]
    )
    minor = np.vstack(
        [rng.normal(c, 0.058, (5, 2)) for c in [[0.28, 0.63], [0.52, 0.32], [0.72, 0.58]]]
    )
    major, minor = [np.clip(x, 0.02, 0.98) for x in (major, minor)]
    n = len(major) - len(minor)

    def records(level, points, extra, radii):
        result = []
        for tag, cloud in zip(["majority", "minority", "synthetic"], [points, minor, extra]):
            for i, point in enumerate(cloud):
                radius = radii[i] if tag == "minority" else 0.0
                result.append((level, tag + str(i), tag, *point, radius))
        return result

    spheres, regions, methods = [], [], []
    for energy in WIDTHS:
        radii, moved = _clean(major, minor, energy)
        extra = _sample(rng, minor, radii, n, "LEH", 0.25)
        spheres.extend(records(energy, moved, extra, radii))
    radii, _ = _clean(major, minor, 0.5)
    for region in REGIONS:
        extra = _sample(rng, minor, radii, n, region, 0.25)
        regions.extend(records(region, major, extra, radii))
    radii, moved = _clean(major, minor, 0.25)
    for method in SAMPLERS:
        points = major
        if method == "Original":
            extra = []
        elif method in ("SMOTE", "Bord"):
            pool = np.arange(len(minor))
            if method == "Bord":
                nearest = cdist(minor, np.vstack([minor, major])).argsort(axis=1)[:, 1:11]
                counts = (nearest >= len(minor)).sum(axis=1)
                pool = pool[(counts >= 5) & (counts < 10)]
            index = rng.choice(pool, n)
            neighbor = cdist(minor, minor).argsort(axis=1)[index, rng.integers(1, 6, n)]
            extra = minor[index] + rng.random((n, 1)) * (minor[neighbor] - minor[index])
        elif method == "RBO":
            extra = _rbo(rng, major, minor, n)
        else:
            points = moved
            extra = _sample(rng, minor, radii, n, "LEH" if method == "CCR" else "E", 0.1)
        methods.extend(row[:-1] for row in records(method, points, extra, radii))
    return {
        "rb_spheres": example(
            spheres, "energy id role x y radius", "模拟二维训练集，15 个种子，能量逐档独立变化"
        ),
        "rb_regions": example(
            regions, "region id role x y radius", "模拟训练集，候选池和取整参照作者代码，非原文点位"
        ),
        "rb_methods": example(
            methods,
            "method id role x y",
            "同一二维模拟训练集，RBO 采用局部势差搜索；点云示意不能比较分类效果",
        ),
    }


def tabular_examples(seed: int) -> dict:
    """Keep random streams independent of earlier gallery families."""
    return {
        **_climb(np.random.default_rng(seed + 1700)),
        **_scores(np.random.default_rng(seed + 1701)),
        **_spatial(np.random.default_rng(seed + 1702)),
    }
