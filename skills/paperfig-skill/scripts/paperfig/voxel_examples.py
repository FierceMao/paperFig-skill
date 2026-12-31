"""Simulated scores, channel inventories and training fractions; no imaging records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .voxel_logits import cloud_stats, logit_blocks


def _budgets(rng: np.random.Generator) -> pd.DataFrame:
    """Keep sample count and normalized training budget as separate columns."""
    rows = []
    specs = [
        ("Set A", "Core", [1, 0.5, 0.2, 0.1, 0.05]),
        ("Set B", "Lesion", [1, 0.5, 0.4, 0.3]),
        *(("Set C", target, [1, 0.25]) for target in ["Organ A", "Organ B", "Organ C", "Vein"]),
        *(
            ("Set D", target, fracs)
            for fracs in [[1, 0.5, 0.2], [1, 0.5, 0.2, 0.1, 0.05]]
            for target in ["Kidney", "Mass"]
        ),
    ]
    for i, (dataset, target, fracs) in enumerate(specs):
        for a in fracs:
            sensitivity = np.clip(
                0.81
                + 0.05 * np.sin(i)
                - (0.32 + 0.19 * (i % 3)) * (1 - a) ** 2
                + rng.normal(0, 0.02),
                0.05,
                0.99,
            )
            precision = np.clip(0.84 - 0.035 * (1 - a) + rng.normal(0, 0.03), 0.05, 0.99)
            raw = 2 * sensitivity * precision / (sensitivity + precision) - 0.03
            train = 0.92 + 0.07 * (1 - a) + rng.uniform(-0.03, 0)
            rows.append(
                (
                    dataset,
                    "Net A" if i < 8 else "Net B",
                    target,
                    "raw",
                    a,
                    round(a * 200),
                    raw,
                    sensitivity,
                    precision,
                    train,
                )
            )
    return pd.DataFrame(
        rows,
        columns=(
            "dataset model target protocol fraction n_train test_dsc sensitivity precision train_dsc"
        ).split(),
    )


def _intensities(rng: np.random.Generator) -> pd.DataFrame:
    """Generate class-conditional distributions on channel-specific bin grids."""
    rows = []
    for k, channel in enumerate(["T1", "T1-weighted", "T2", "FLAIR", "T1-weighted", "CT"]):
        edges = np.linspace(-4, 6.5, 101)
        dataset = "Set A" if k < 4 else "Set B" if k == 4 else "Set C"
        labels = ["Healthy", "Tumor" if k < 4 else "Lesion"]
        if k == 5:
            labels = ["Healthy", "Kidney", "Tumor"]
        for j, tag in enumerate(labels):
            mu = [0.23, -0.55, 1.32, 1.8, -0.44, 0.55][k] * j
            sigma = 0.45 + 0.1 * k + 0.23 * j
            vals = rng.normal(mu, sigma, 15000 if j == 0 else 3700)
            count = np.histogram(vals, edges)[0]
            rows.extend(
                (dataset, channel, tag, low, high, n)
                for low, high, n in zip(edges, edges[1:], count)
            )
    return pd.DataFrame(rows, columns="dataset channel label left right count".split())


def _make_cloud(rng: np.random.Generator, classes: int, focus: bool, matrix: bool) -> pd.DataFrame:
    """Simulate matched voxel IDs and avoid pseudo-pairing distinct subjects."""
    groups = [1, 0.5, 0.4, 0.3] if focus else [1, 0.5, 0.2, 0.1, 0.05]
    methods = [
        "Vanilla",
        "Margin",
        "Asym. margin",
        "Focal",
        "Asym. focal",
        "Adversarial",
        "Asym. adv.",
        "Mixup",
        "Asym. mixup",
        "Combined",
        "Asym. comb.",
    ]
    if classes == 3:
        methods = ["No aug.", "Augment", "Asym. aug.", *methods[1:]]
    names = ["BG", "Lesion" if focus else "FG"] if classes == 2 else ["BG", "Kidney", "Tumor"]
    rows = []
    count = 66 if matrix else 145
    for i, g in enumerate(methods if matrix else groups):
        fraction = (0.05 if classes == 2 else 0.1) if matrix else g
        scarcity = ((1 - fraction) / (0.7 if focus else 0.95)) ** 2
        for label in range(classes):
            for phase in ["train", "test"]:
                direction = np.full(classes, -1 / (classes - 1))
                direction[label] = 1
                small = label == classes - 1
                mu = 6.2 if not small else 3.5 + 3 * scarcity
                if phase == "test":
                    mu += 0.3 if label == 0 else -1
                    if small:
                        mu -= 7.5 * scarcity
                        if matrix:
                            mu += 2.2 * ("Asym." in str(g)) + 0.35 * i / len(methods)
                vals = rng.normal(mu, 1.7 if phase == "train" else 2.6, size=(count, 1)) * direction
                vals += rng.normal(size=vals.shape) * (0.35 if classes == 2 else 2)
                if focus:
                    vals *= 0.63
                for j, row in enumerate(vals):
                    record = [
                        f"{phase}{j % 4}",
                        f"v{label}_{j}",
                        phase,
                        fraction,
                        label,
                        names[label],
                        *row,
                    ]
                    if matrix:
                        record.append(g)
                    rows.append(record)
    columns = "subject voxel phase fraction label class_name".split()
    columns.extend(f"z{i}" for i in range(classes))
    if matrix:
        columns.append("method")
    return pd.DataFrame(rows, columns=columns)


def voxel_examples(seed: int) -> dict:
    """Use one explicit synthetic source for the three views and their summary."""
    rng = np.random.default_rng(seed + 1221)
    shifts = []
    result = {}
    for plot, classes, focus, matrix in [
        ("voxel_shift", 2, False, False),
        ("organ_shift", 3, False, False),
        ("lesion_shift", 2, True, False),
        ("voxel_methods", 2, False, True),
        ("organ_methods", 3, False, True),
    ]:
        data = _make_cloud(rng, classes, focus, matrix)
        result[plot] = (data, "模拟两阶段体素分数及标识，不含病例记录或已训练模型输出")
        if not matrix:
            d, cols, _, _ = logit_blocks(data, classes, False)
            name = {"voxel_shift": "Set A", "organ_shift": "Set B", "lesion_shift": "Set C"}[plot]
            for (a, k), group in d.groupby(["fraction", "label"]):
                stats, _ = cloud_stats(group, cols, int(k))
                shifts.append((name, a, k, group.class_name.iloc[0], stats["shift"]))
    result["voxel_delta"] = (
        pd.DataFrame(shifts, columns="dataset fraction label class_name shift".split()),
        "来自本库三组模拟点云，按真类计算原始分数的测试均值减训练均值",
    )
    result["voxel_budget"] = (_budgets(rng), "分别模拟各任务的训练和测试汇总，不使用论文表格")
    result["voxel_focal"] = (
        pd.DataFrame(
            {
                "probability": np.unique(
                    np.r_[np.geomspace(0.0001, 0.05, 91), np.linspace(0.05, 1, 951)]
                )
            }
        ),
        "真类分量的解析对照，γ 取 0、1、2、4",
    )
    counts = [20310, 147, 86, 53, 12, 5, 621, 152, 31, 38, 16, 23, 4, 6]
    table = pd.DataFrame(
        {
            "index": list(range(14)),
            "label": ["BG", *[f"c{k}" for k in range(1, 14)]],
            "count": np.array(counts) * 10000,
            "rare": [int(i in {4, 5, 8, 9, 10, 11, 12, 13}) for i in range(14)],
        }
    )
    result["voxel_counts"] = (table, "模拟背景及十三个前景类的计数，预先声明八个稀有类")
    result["voxel_intensity"] = (_intensities(rng), "同通道同箱边界的模拟计数，按真实类别分组")
    return result
