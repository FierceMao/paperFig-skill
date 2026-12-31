"""Seeded synthetic shapes, paired scores and feasible sensitivity cells."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons

from .simplicial import METHODS


def shapes(rng: np.random.Generator) -> pd.DataFrame:
    """Simulate the four geometries with 300 blue and 50 red points each."""
    moon, labels = make_moons(n_samples=(300, 50), noise=0.18, random_state=123)
    frames = []
    for shape in ("moons", "swiss_roll", "gaussian_ring", "rings"):
        for label, count in enumerate((300, 50)):
            angle = rng.uniform(0, 2 * np.pi, count)
            if shape == "moons":
                xy = moon[labels == label]
            elif shape == "swiss_roll":
                t = rng.uniform(1.5 * np.pi, 4.5 * np.pi, count)
                xy = t[:, None] * np.column_stack(
                    [np.cos(t + label * np.pi), np.sin(t + label * np.pi)]
                )
                xy += rng.normal(0, 0.52, (count, 2))
            elif shape == "gaussian_ring" and not label:
                xy = rng.normal(0, 0.55, (count, 2))
            else:
                radius = 2.15 if shape == "gaussian_ring" else 1.0 if label else 0.8
                xy = radius * np.column_stack([np.cos(angle), np.sin(angle)])
                xy += rng.normal(0, 0.34 if shape == "gaussian_ring" else 0.057, (count, 2))
            role = "minority" if label else "majority"
            frames.append(
                pd.DataFrame(
                    {
                        "shape": shape,
                        "id": [role + str(j) for j in range(count)],
                        "role": role,
                        "x": xy[:, 0],
                        "y": xy[:, 1],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def simplicial_examples(seed: int) -> dict:
    """Use invented task IDs; never imply empirical ranks from the source."""
    rng = np.random.default_rng(seed + 21230)
    tasks = [f"Task {i:02d}" for i in range(1, 22)]
    result = {"simple_shapes": (shapes(rng), "四种训练分布的模拟样本，每面板 300:50，未进行重采样")}
    for metric, kind in [("F1", "simple_fone"), ("MCC", "simple_mcc")]:
        rows = []
        effects = rng.permutation(np.linspace(-0.091, 0.091, len(METHODS)))
        for task in tasks:
            base = rng.uniform(0.32, 0.81)
            for i in range(len(METHODS)):
                score = float(np.clip(base + effects[i] + rng.normal(0, 0.083), 0.01, 0.995))
                rows.append((task, f"Method {chr(65 + i)}", metric, score))
        result[kind] = (
            pd.DataFrame(rows, columns=["dataset", "method", "metric", "value"]),
            f"21 个模拟任务与 14 个匿名方法，每格一个 {metric}，不对应任何实际算法",
        )
    rows = []
    for task in tasks:
        base = rng.uniform(0.25, 0.84)
        for k in range(3, 12, 2):
            smote = base + rng.normal(0, 0.016)
            curve = rng.normal(0, 0.014, k - 2).cumsum() + base
            for p, y in enumerate(curve, 3):
                rows.append((task, k, p, float(np.clip(y, 0.0, 1.0)), smote))
    result["simple_sweep"] = (
        pd.DataFrame(rows, columns="dataset k p f1 smote_f1".split()),
        "同一模拟分类器，21 个任务的训练折内验证 F1；曲线仅演示参数网格",
    )
    return result
