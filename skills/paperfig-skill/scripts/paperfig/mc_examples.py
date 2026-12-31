"""Original synthetic examples of the MC-CCR panels. No published observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .mc_geometry import CLASSES, GENERATED, LABELS, SAMPLERS
from .mc_noise import CLASSIFIERS, METHODS, METRICS, NOISE


def _spheres(rng: np.random.Generator) -> dict:
    """Build small, realized Euclidean configurations with interior synthetic points."""
    center = np.array([[0.5, 0.5]])
    seeds = rng.uniform(0.11, 0.89, (21, 2))
    major = rng.uniform(0.035, 0.965, (86, 2))
    radii = np.full(len(seeds), 0.1)
    for i, point in enumerate(seeds):
        budget = 0.1
        radius = 0.0
        for j, dist in enumerate(sorted(np.linalg.norm(major - point, axis=1)), 1):
            if (dist - radius) * j >= budget:
                radius += budget / j
                break
            budget -= (dist - radius) * j
            radius = dist
        radii[i] = radius
    ids = rng.choice(len(seeds), size=61, p=(1 / radii) / (1 / radii).sum())
    direction = rng.uniform(0, 2 * np.pi, len(ids))
    delta = np.stack((np.cos(direction), np.sin(direction)), axis=1)
    synth = seeds[ids] + delta * (radii[ids] * rng.random(len(ids)))[:, None]
    result = {}
    for name, pts, others, r, z in [
        ("mc_orbits", center, np.array([[0.59, 0.525], [0.35, 0.585], [0.61, 0.794]]), [0.416], []),
        ("mc_binary", seeds, major, radii, synth),
    ]:
        rows = [(f"p{i}", "minority", *p, q) for i, (p, q) in enumerate(zip(pts, r))]
        rows.extend((f"m{i}", "majority", *p, 0.0) for i, p in enumerate(others))
        rows.extend((f"s{i}", "synthetic", *p, 0.0) for i, p in enumerate(z))
        result[name] = (
            pd.DataFrame(rows, columns="id role x y radius".split()),
            "模拟二维欧氏作用球及训练点，仅作示意",
        )
    return result


def _multi(rng: np.random.Generator) -> dict:
    """Supply explicit input IDs, selected observations and illustrative overlays."""
    rows = []
    anchors = [(0.49, 0.84), (0.39, 0.55), (0.59, 0.29), (0.67, 0.1), (0.88, 0.81)]
    for role, count, mu in zip(CLASSES, (24, 10, 24, 8, 4), anchors):
        points = rng.normal(mu, (0.21 if count > 4 else 0.04, 0.072), (count, 2)).clip(0.035, 0.965)
        for i, xy in enumerate(points):
            chosen = role.startswith("large_") and i < 12
            delta = rng.uniform(-0.04, 0.04, 2) if chosen and i % 4 == 0 else (0.0, 0.0)
            rows.append((role + str(i), role, *xy, int(chosen), *delta))
    for i, row in enumerate([row for row in rows if row[1] == "target"]):
        rows.append((f"z{i}", "synthetic", *(row[2:4] + rng.normal(0, 0.03, 2)), 0, 0.0, 0.0))
    stages = pd.DataFrame(rows, columns="id role x y selected dx dy".split())
    clouds = [
        np.vstack(
            [rng.normal([0.48, 0.63], 0.10, (158, 2)), rng.normal([0.59, 0.26], 0.065, (64, 2))]
        ),
        rng.normal([0.25, 0.22], 0.064, (35, 2)),
        rng.normal([0.79, 0.61], 0.063, (30, 2)),
        np.array([[0.56, 0.61], [0.47, 0.47], [0.4, 0.76]]),
    ]
    back = [(name + str(i), name, *xy) for name, c in zip(LABELS, clouds) for i, xy in enumerate(c)]
    panels = []
    for j, method in enumerate(SAMPLERS):
        panels.extend((method, *row) for row in back)
        if j == 0:
            continue
        for h, role in enumerate(GENERATED):
            pool = clouds[h + 1]
            z = pool[rng.integers(len(pool), size=155)] + rng.normal(0, 0.024, (155, 2))
            if j < 3:
                w = rng.uniform(0.12, 0.96, (40, 1))
                z[:40] = (1 - w) * z[:40] + w * clouds[-1][rng.integers(3, size=40)]
            panels.extend((method, role + str(i), role, *v) for i, v in enumerate(z))
    return {
        "mc_decomposition": (stages, "五类模拟样本，仅演示一个目标类的分解，位移为示意值"),
        "mc_comparison": (
            pd.DataFrame(panels, columns="method id role x y".split()),
            "示意图：各叠加层均由模拟坐标组成，并非对应算法的运行结果",
        ),
    }


def mc_examples(seed: int) -> dict:
    """Construct full designs without reporting artificial scores as findings."""
    rng = np.random.default_rng(seed + 3217)
    result = {**_spheres(rng), **_multi(rng)}
    for name, total in (("mc_clean_counts", 20), ("mc_noisy_counts", 100)):
        rows = [
            (clf, metric, method, *rng.multinomial(total, rng.dirichlet([8, 2, 3])))
            for clf in CLASSIFIERS
            for metric in METRICS
            for method in METHODS[1:]
        ]
        result[name] = (
            pd.DataFrame(
                rows, columns="classifier metric baseline better unresolved worse".split()
            ),
            "随机生成的比较计数，只演示分面和读图方式，未进行统计检验",
        )
    rows = []
    for i in range(20):
        base = rng.uniform(0.55, 0.91)
        for method in METHODS:
            offset = rng.normal(0, 0.039)
            loss = rng.uniform(0.55, 1.4)
            for pct in NOISE:
                value = base + offset - loss * (pct / 100) ** 1.17 + rng.normal(0, 0.014)
                rows.append((f"Task {i + 1:02d}", method, pct, np.clip(value, 0.02, 0.98)))
    result["mc_noise"] = (
        pd.DataFrame(rows, columns="dataset method noise_pct cba".split()),
        "20 个虚拟任务的训练标签噪声模拟，无真实分类器成绩",
    )
    rows = []
    for metric in METRICS:
        for method in METHODS:
            loss = rng.uniform(0.13, 0.43)
            for n in range(1, 11):
                for pct in NOISE[1:]:
                    score = 0.63 - loss * (n / 10) * (pct / 15) + rng.normal(0, 0.024)
                    rows.append(
                        (
                            method,
                            metric,
                            n,
                            pct,
                            np.clip(1 - score if metric == "CEN" else score, 0.01, 0.99),
                        )
                    )
    result["mc_affected"] = (
        pd.DataFrame(rows, columns="method metric affected noise_pct value".split()),
        "十类模拟数据，仅演示不同受噪类别数的汇总，不是 Yeast 实验",
    )
    return result
