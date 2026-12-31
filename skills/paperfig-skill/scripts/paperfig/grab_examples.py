"""Deterministic artificial trajectories for inspecting the Fed-GraB layouts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .grab_statistics import METHODS, gradient_logs


def _trajectories(kind: str, rng: np.random.Generator) -> pd.DataFrame:
    """Synthesize magnitude increments, then use the same reducer as real logs."""
    pid = kind == "grab_pid"
    clients = 12 if kind == "grab_clients" else 1
    n = 1000 if pid else 1500
    x = np.arange(n)
    paths = []
    for i, method in enumerate(METHODS[kind]):
        for c in range(clients):
            if pid:
                center = [-2.7, -0.93, 0.12, 0.21, 0][i] * (1 - np.exp(-x / 100))
                y = center + rng.normal(0, [0.08, 0.11, 0.21, 0.08, 0.07][i], n)
                if i >= 2:
                    y[::29] += rng.normal(0, [1.2, 0.5, 0.32][i - 2], len(y[::29]))
            elif clients == 1:
                y = [-2.04, -1.63, -0.04][i] * (1 - np.exp(-x / 680)) + rng.normal(0, 0.19, n)
                y = np.interp(x, x[::14], y[::14])
            else:
                slope = rng.normal(-1.45, 0.93) if not i else rng.normal(-0.06, 0.08)
                y = slope * (0.24 + 0.76 * x / n) + rng.normal(0, 0.13, n)
            increments = np.diff(y, prepend=0)
            paths.append(
                pd.DataFrame(
                    {
                        "method": method,
                        "client": c,
                        "iteration": x,
                        "positive": np.maximum(increments, 0),
                        "negative": np.maximum(-increments, 0),
                    }
                )
            )
    return gradient_logs(pd.concat(paths, ignore_index=True), kind)


def _population(rng: np.random.Generator) -> pd.DataFrame:
    """Sample separate count grids with fixed class totals, including zeros."""
    rows = []
    for classes in (10, 100):
        for label, mass in enumerate(np.geomspace(900, 23, classes).round().astype(int)):
            v = rng.multinomial(mass, rng.dirichlet(np.full(20, 1.75)))
            rows.extend((f"Set {classes}", c, label, count) for c, count in enumerate(v))
    return pd.DataFrame(rows, columns="dataset client label count".split())


def grab_examples(seed: int) -> dict:
    """Build examples with familiar legend names but no measurements from the paper."""
    rng = np.random.default_rng(seed + 357)
    note = "仅为模拟数据，用于展示版式，不比较论文算法"
    examples = {
        k: (_trajectories(k, rng), note) for k in ("grab_trace", "grab_clients", "grab_pid")
    }
    examples["grab_matrix"] = (
        _population(rng),
        "模拟两个数据集的训练计数，色深仅在各自面板内部比较",
    )
    frames = []
    r = np.arange(1, 201)
    for i, ratio in enumerate((10, 50, 100)):
        noise = rng.normal(0, 0.011, len(r))
        decay = np.exp(-r / (19 + i * 3))
        for key, values in [
            ("distance", 0.14 + i * 0.092 + 0.57 * decay + noise),
            ("recall", 0.88 + 0.05 * i - 0.75 * decay + noise),
        ]:
            frames.append(
                pd.DataFrame(
                    {
                        "ratio": ratio,
                        "round": r,
                        "metric": key,
                        "value": np.clip(values, 0, 1),
                        "basis": "probability",
                    }
                )
            )
    examples["grab_prior"] = (pd.concat(frames, ignore_index=True), note)
    r = np.arange(1, 501)
    levels = np.array([5, 7, 9, 11, 13, 15, 17, 19, 25, 30, 35, 40, 50])
    for k, x, axis in [("grab_scope", r, "round"), ("grab_sweep", levels, "ratio")]:
        rows = []
        for i, m in enumerate(METHODS[k]):
            if k == "grab_scope":
                y = 0.744 + 0.041 * i - 0.62 * np.exp(-x / 45) + rng.normal(0, 0.006, len(x))
            else:
                y = 0.913 - (0.145 - 0.016 * i) * (x / 50) ** 0.67 + rng.normal(0, 0.003, len(x))
            rows.append(pd.DataFrame({"method": m, axis: x, "accuracy": y, "basis": "measured"}))
        d = pd.concat(rows, ignore_index=True)
        if k == "grab_scope":
            d["ratio"] = 10
        examples[k] = (d, note)
    counts = np.array([214, 72, 0, 3, 23, 41, 1, 15, 2, 1])
    baseline = np.clip(0.17 + np.log1p(counts) * 0.16 + rng.normal(0, 0.081, 10), 0, 0.98)
    proposed = np.clip(0.59 + baseline * 0.35 + rng.normal(0, 0.087, 10), 0, 0.97)
    examples["grab_class"] = (
        pd.DataFrame(
            {
                "label": np.arange(10),
                "count": counts,
                "baseline": baseline,
                "proposed": proposed,
                "basis": "measured",
            }
        ),
        note,
    )
    start = np.arange(10)
    examples["grab_suffix"] = (
        pd.DataFrame(
            {
                "first": start,
                "last": 9,
                "accuracy": 0.761 - 0.00165 * (start - 4.5) ** 2 + rng.normal(0, 0.007, 10),
                "dpa": 0.769,
                "basis": "measured",
            }
        ),
        note,
    )
    targets = [-20, -15, -10, -5, -3, -1, 0, 1, 3, 5, 10, 15, 20]
    examples["grab_target"] = (
        pd.DataFrame(
            {
                "target": targets,
                "accuracy": rng.normal(0.817, 0.003, len(targets)),
                "fedavg": 0.79,
                "basis": "measured",
            }
        ),
        note,
    )
    return examples
