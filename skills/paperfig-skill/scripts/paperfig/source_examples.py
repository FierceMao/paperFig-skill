"""Seeded illustrations of source layouts. No published observations are embedded."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons

from .diversity_study import COLUMNS, trial

DATASETS = [f"D{i:02}" for i in range(1, 21)]


def demo_points(rng: np.random.Generator) -> dict:
    """Build aligned toy observations; variant labels are not algorithm outputs."""
    result = {}
    xy, y = make_moons(n_samples=(800, 100), noise=0.31, random_state=137)
    frames = []
    for j in range(9):
        name = "Raw" if j == 0 else f"Variant {j}"
        keep = (y == 1) | (rng.random(len(y)) < 0.14) if j in (4, 5) else np.ones(len(y), bool)
        base = pd.DataFrame(xy[keep], columns=["x", "y"]).assign(
            role=np.where(y[keep], "minority", "majority")
        )
        frames.append(base.assign(method=name))
        if j and j not in (4, 5):
            extra = rng.choice(xy[y == 1], size=370, replace=True) + rng.normal(
                0, 0.03 + 0.022 * j, (370, 2)
            )
            frames.append(
                pd.DataFrame(extra, columns=["x", "y"]).assign(role="synthetic", method=name)
            )
    moons = pd.concat(frames, ignore_index=True)
    result["chre_samples"] = (
        moons,
        "双月形训练集，原始 800 个多数类、100 个少数类，变体仅作布局示意",
    )
    # Preserve a fixed original cloud across PBLO-style panels.
    cloud = rng.normal([-0.48, 0], [0.57, 0.84], (225, 2))
    minority = rng.normal([0.74, 0.15], [0.41, 0.68], (32, 2))
    blocks = []
    for j in range(9):
        extra = rng.choice(minority, size=165 if j else 0) + rng.normal(
            0, 0.05 + j * 0.016, (165 if j else 0, 2)
        )
        block = pd.DataFrame(np.vstack((cloud, minority, extra)), columns=["x", "y"])
        block["role"] = (
            ["majority"] * len(cloud) + ["minority"] * len(minority) + ["synthetic"] * len(extra)
        )
        blocks.append(
            block.assign(method=f"Variant {j}" if j else "Raw", gmean=0.62 + 0.23 * rng.random())
        )
    points = pd.concat(blocks, ignore_index=True)
    result["pblo_density"] = (points, "模拟训练平面及示例 G-mean，各变体不对应实际算法")
    result["pblo_marginal"] = (points.drop(columns="gmean"), "同一模拟坐标系，不含分类器结果")
    # A moderate imbalance keeps both retained classes visible after equalizing.
    spiral, role = make_moons(n_samples=(435, 285), noise=0.29, random_state=236)
    raw = pd.DataFrame(spiral * 12, columns=["x", "y"]).assign(
        role=np.where(role, "minority", "majority")
    )
    result["rbu_field"] = (
        raw[["x", "y", "role"]].assign(id=raw.index),
        "二维模拟训练样本，依算法迭代删除多数类点",
    )
    frames = []
    for j, s in enumerate([0.075, 0.155, 0.25, 0.45]):
        pos = rng.uniform(0.5 - s, 0.5 + s, (100, 2))
        neg = rng.uniform(0, 1, (1200, 2))
        neg = neg[(abs(neg - 0.5).max(axis=1) > 0.16)][0 : 700 - j * 30]
        overlap = rng.uniform(0, 1, (j * 30, 2))
        frame = pd.DataFrame(np.vstack([neg, overlap, pos]), columns=["x", "y"])
        frames.append(
            frame.assign(
                role=["majority"] * 700 + ["minority"] * 100, id=frame.index, scenario=f"S{j}"
            )
        )
    result["difficulty"] = (pd.concat(frames), "四个独立模拟场景，原始类别比例均为 7:1")
    return result


def demo_benchmarks(rng: np.random.Generator) -> dict:
    """Supply complete paired experiments with fixed units for each field."""
    result = {}
    methods = [f"M{i:02d}" for i in range(1, 20)] + ["Full"]
    hardness = rng.uniform(0.39, 0.98, 20)
    rows = [
        (ds, m, np.clip(hardness[j] + 0.014 * i + rng.normal(0, 0.097) - 0.12, 0.05, 1))
        for j, ds in enumerate(DATASETS)
        for i, m in enumerate(methods)
    ]
    values = pd.DataFrame(rows, columns=["dataset", "method", "value"])
    result["pblo_significance"] = (values, "20 个模拟数据集和 20 个方法，G-mean 为 0 至 1 的比例")
    result["pairwise"] = (
        values[values.method.isin(methods[-13:])],
        "20 个模拟测试集，MLP，配对 G-mean",
    )
    rows = []
    for i, ds in enumerate(DATASETS):
        for j, m in enumerate(methods[-14:]):
            for clf, metric in product(["SVM", "MLP", "KNN"], ["AUC", "F-measure"]):
                val = (
                    hardness[i]
                    + (j - 8) * 0.011
                    + (0.085 if metric == "AUC" else -0.16)
                    + rng.normal(0, 0.15)
                )
                rows.append((ds, m, clf, metric, np.clip(val, 0.01, 1)))
    result["chre_box"] = (
        pd.DataFrame(rows, columns=["dataset", "method", "classifier", "metric", "value"]),
        "每种分类器和方法在每个模拟测试集上各提供一项交叉验证汇总",
    )
    rows = []
    for i, ds in enumerate(DATASETS):
        for metric, base, slope in [
            ("AUC", 0.913, -0.001),
            ("G-mean", 0.827, 0.00025),
            ("F1", 0.65, -0.005),
        ]:
            level = base + rng.normal(0, {"AUC": 0.065, "G-mean": 0.11, "F1": 0.22}[metric])
            for t in (1, 3, 5, 10):
                change = 0.009 if t == 3 and metric == "G-mean" else 0
                rows.append(
                    (
                        ds,
                        t,
                        metric,
                        np.clip(level + t * slope + change + rng.normal(0, 0.006), 0, 1),
                    )
                )
    result["pblo_sensitivity"] = (
        pd.DataFrame(rows, columns=["dataset", "target_ir", "metric", "value"]),
        "20 个模拟测试集，按数据集配对，目标不平衡率为 1、3、5 和 10",
    )
    rows = []
    for j, name in enumerate(methods[-7:]):
        for i, ds in enumerate(DATASETS):
            gm = np.clip(hardness[i] + j * 0.015 + rng.normal(0, 0.07), 0, 1)
            rows.append(
                (
                    ds,
                    name,
                    gm,
                    np.clip(gm - 0.11, 0, 1),
                    gm - 0.19,
                    [0.12, 0.19, 0.65, 0.32, 0.57, 2.2, 11.4][j],
                    "time_s",
                )
            )
    result["cost_tradeoff"] = (
        pd.DataFrame(rows, columns=["dataset", "method", "gmean", "f1", "mcc", "cost", "resource"]),
        "20 个模拟测试集，MLP，独立成本实验的每方法平均耗时以秒计",
    )
    rows = []
    families = ["Under", "Clean", "Over", "Under ens.", "Over ens.", "Cost"]
    for i, ds in enumerate(DATASETS):
        base = 0.61 - (i // 5) * 0.065 + rng.normal(0, 0.063)
        rows.append((ds, [3, 5, 12, 50][i // 5], "Base", "Base", 0.42, np.clip(base, 0, 1)))
        for j, family in enumerate(families):
            for v in range(3):
                mean = base + (0.07 if j in (3, 4) else -0.01) + 0.02 * v + rng.normal(0, 0.055)
                rows.append(
                    (
                        ds,
                        [3, 5, 12, 50][i // 5],
                        f"{'UCOTEF'[j]}{v + 1}",
                        family,
                        (1 + i // 5) * (1 + j**1.7 + v * 1.4) * rng.uniform(0.6, 1.5),
                        np.clip(mean, 0, 1),
                    )
                )
    costs = pd.DataFrame(rows, columns=["dataset", "ir", "method", "family", "seconds", "auprc"])
    result["win_matrix"] = (
        costs[["dataset", "method", "family", "auprc"]],
        "20 个模拟数据集，按 AUPRC 严格比较",
    )
    result["climb_runtime"] = (
        costs[~costs.method.str.endswith("3")],
        "20 个模拟数据集，秒，按四档原始 IR 汇总",
    )
    return result


def demo_robustness(rng: np.random.Generator) -> dict:
    """Illustrate independent score logs and contribution logs, not a fitted CHRE."""
    auc, logs = [], []
    for ds in DATASETS[:10]:
        for j in range(12):
            initial = rng.uniform(0.75, 0.98)
            rate = rng.uniform(0.22, 1.9)
            for noise in [0.0, 0.05, 0.1, 0.15, 0.2]:
                auc.append(
                    (
                        ds,
                        f"M{j + 1}",
                        noise,
                        min(0.999, initial - noise * rate + rng.normal(0, 0.018)),
                    )
                )
        for noise in [0.05, 0.1, 0.15, 0.2]:
            for i in range(120):
                group = "Origin" if i < 55 else "Noise"
                v = rng.beta(7, 4) if i < 55 else rng.beta(2, 6)
                logs.append((ds, noise, group, i, v))
    return {
        "noise_auc": (
            pd.DataFrame(auc, columns=["dataset", "method", "noise", "auc"]),
            "模拟 SVM 测试 AUC，仅在训练集翻转多数类标签",
        ),
        "noise_kde": (
            pd.DataFrame(logs, columns=["dataset", "noise", "group", "id", "v"]),
            "模拟训练样本的贡献值记录，非算法估计",
        ),
    }


def demo_diversity(rng: np.random.Generator) -> tuple:
    """Run a reduced uniform simulation using actual nearest-neighbor interpolation."""
    rows = []
    for n in (50, 100, 250, 500, 1000, 2000, 3000, 5000):
        for repeat in range(5):
            rows.extend(
                trial(rng.uniform(-3, 3, (n, 2)), rng.uniform(-3, 3, (240, 2)), repeat, rng)
            )
    return pd.DataFrame(
        rows, columns=COLUMNS
    ), "二维均匀分布模拟，每个 n 重复 5 次，每组 240 点；非原论文数值"


def demo_distance_panels(seed: int) -> dict:
    """Generate paired synthetic samples, never the Phoneme source records."""
    rng = np.random.default_rng(seed)
    pool = rng.normal(size=(860, 5))
    result = {}
    for name, sizes, context in [
        (
            "phoneme_diversity",
            (25, 50, 125, 250, 375),
            "示意：模拟五维点等分，非 Phoneme，重复 6 次",
        ),
        (
            "absolute_distance",
            (50, 100, 150, 200, 300, 500, 750, 1000),
            "示意：一维均匀分布，每组 220 个合成点，重复 6 次",
        ),
    ]:
        rows = []
        for n in sizes:
            for i in range(6):
                if name == "phoneme_diversity":
                    x, fresh = np.split(pool[rng.choice(len(pool), 2 * n, replace=False)], 2)
                else:
                    x, fresh = rng.uniform(-3, 3, (n, 1)), rng.uniform(-3, 3, (220, 1))
                rows.extend(trial(x, fresh, i, rng))
        result[name] = pd.DataFrame(rows, columns=COLUMNS), context
    return result


def demo_predictions(rng: np.random.Generator) -> dict:
    """Use matched identifiers and truth labels for shared prediction panels."""
    truth = (rng.random(1500) < 0.16).astype(int)
    score = np.where(truth, rng.beta(4, 2, len(truth)), rng.beta(1.1, 8, len(truth)))
    d = pd.DataFrame({"id": np.arange(len(truth)), "truth": truth, "score": score})
    calibrations = []
    for method, conf in [
        ("Model A", 0.04 + 0.96 * rng.beta(2, 3, len(truth))),
        ("Model B", 0.05 + 0.95 * rng.beta(4, 0.6, len(truth))),
    ]:
        pred = np.where(
            rng.random(len(truth)) < conf * (1 if method == "Model A" else 0.78),
            np.arange(len(truth)) % 25,
            (np.arange(len(truth)) + 1) % 25,
        )
        calibrations.append(
            pd.DataFrame(
                {
                    "method": method,
                    "id": d.id,
                    "truth": d.id % 25,
                    "prediction": pred,
                    "confidence": conf,
                }
            )
        )
    return {
        "loss_cdf": (d, "同一模型的模拟前景与背景概率"),
        "paired_roc_pr": (d, "模拟测试集，正类标签为 1"),
        "reliability": (
            pd.concat(calibrations),
            "两个模拟模型，同一批 25 类测试样本，输入为预测类别的置信度",
        ),
    }


def demo_recognition(rng: np.random.Generator) -> dict:
    """Make reproducible class order, norm, routing and factorial inputs."""
    counts, weights, matrix, routing, phases, configs = [], [], [], [], [], []
    for size in (10, 100):
        name = f"Toy-{size}-LT"
        for i, n in enumerate(np.geomspace(50000 // size, 1000 // size, size).round().astype(int)):
            counts.append((name, i, n))
            for method, run in product(["Momentum", "Adam"], range(5)):
                target = (11.0 - 5.6 * i / size) if method == "Momentum" else (6.0 + 4.0 * i / size)
                direction = rng.normal(size=4)
                vector = direction / np.linalg.norm(direction) * rng.normal(target, 0.43)
                weights.extend((name, method, run, i, n, j, v) for j, v in enumerate(vector))
    for method, j in zip(["CE", "Adjusted", "Balanced"], range(3)):
        for i in range(1000):
            cls = i // 100
            pred = cls if rng.random() < 0.94 - (cls * 0.044) / (j + 1) else rng.integers(0, 10)
            matrix.append((method, i, f"C{cls}", f"C{pred}"))
    for n, cap in product([180, 52, 12], [3, 4]):
        for i in range(300):
            used = (
                1
                if rng.random() < (n / 300 + 0.08)
                else (cap if rng.random() < 0.7 else rng.integers(2, cap + 1))
            )
            routing.append((f"{n}-{i}", f"C{n}", n, cap, used))
    for j, method in enumerate(("A", "B", "C")):
        for e in range(1, 201):
            step = 0.10 * (1 - np.exp(-max(0, e - 160) / 4))
            tr = 0.57 * np.exp(-e / (16 + 8 * j)) + 0.092 + 0.035 * j - 0.77 * step
            te = 0.42 * np.exp(-e / (24 + 4 * j)) + 0.36 - 0.022 * j - 0.83 * step
            phases.append((method, e, max(0, tr + rng.normal(0, 0.007)), te + rng.normal(0, 0.01)))
    for rho, j, t in product([50, 100, 250], range(4), range(11)):
        eta = [19.0, 9.0, 4.0, 2.33, 1.5, 1.0, 0.67, 0.43, 0.25, 0.11, 0.05][t]
        head = 0.884 - 0.002 * t + 0.008 * j - 0.014 * (j == 2) + rng.normal(0, 0.004)
        tail = 0.70 + 0.019 * j - 0.0002 * rho + 0.012 * np.cos(t) + rng.normal(0, 0.008)
        for group, v in [("All", (eta * head + tail) / (eta + 1)), ("Head", head), ("Tail", tail)]:
            configs.append((rho, eta, f"Model {j + 1}", group, v))
    lt = pd.DataFrame(configs, columns=["rho", "eta", "method", "group", "accuracy"])
    return {
        "effective_n": (
            pd.DataFrame(counts, columns=["dataset", "class", "train_n"]),
            "两组模拟长尾训练计数，最大最小频数比 50",
        ),
        "weight_norm": (
            pd.DataFrame(
                weights,
                columns=["dataset", "optimizer", "run", "class", "train_n", "component", "weight"],
            ),
            "两个模拟数据集，各五次独立运行的分类头权重，不含偏置",
        ),
        "class_confusion": (
            pd.DataFrame(matrix, columns=["method", "id", "truth", "prediction"]),
            "同一批 1000 个模拟测试样本，10 类",
        ),
        "expert_usage": (
            pd.DataFrame(routing, columns=["id", "class", "train_n", "capacity", "used"]),
            "模拟路由日志，两个模型共用测试样本",
        ),
        "phase_error": (
            pd.DataFrame(phases, columns=["method", "epoch", "train_error", "test_error"]),
            "模拟逐轮错误率，输入为比例",
        ),
        "lt_grid": (lt, "33 种模拟长尾配置，各组准确率以比例输入"),
        "lt_average": (lt, "与长尾网格图完全相同的 33 种模拟配置"),
    }


def demo_domains(rng: np.random.Generator) -> dict:
    """Provide complete graph and rare-text-category experimental designs."""
    nodes, scale, text = [], [], []
    for dataset, arch, i in product(["Graph A", "Graph B"], ["SAGE", "GCN"], range(3)):
        nodes.append((dataset, arch, "class-" + str(i + 1), 6, int(rng.integers(5, 14))))
    for j, s, r in product(range(7), [0.2, 0.4, 0.6, 0.8, 1.0, 1.2], range(3)):
        scale.append(
            (
                s,
                f"Model {j + 1}",
                r,
                0.912 + 0.003 * j - 0.013 * (s - 0.8) ** 2 + rng.normal(0, 0.0016),
            )
        )
    for doc, freq, cat, g, r in product(
        ["Full", "Titles"], ["low", "very low"], range(4), [0, 0.01, 0.1, 1.0], range(5)
    ):
        base = 0.78 - (freq == "very low") * 0.36 - (doc == "Titles") * 0.05
        step = [0, 0.01, 0.1, 1.0].index(g) * 0.061
        text.append(
            (
                doc,
                freq,
                f"{freq}-{cat}",
                g,
                r,
                base + step + rng.uniform(-0.02, 0.016),
                0.995 - step * 0.02,
                base + 0.012 - step + rng.normal(0, 0.016),
                0.2,
            )
        )
    return {
        "node_counts": (
            pd.DataFrame(nodes, columns=["dataset", "architecture", "class", "labeled", "added"]),
            "两个模拟图数据集，训练集 ρ=0.3",
        ),
        "scale_auc": (
            pd.DataFrame(scale, columns=["scale", "method", "repeat", "auc"]),
            "模拟图节点分类，初始少多比为 0.5",
        ),
        "emco_gamma": (
            pd.DataFrame(
                text,
                columns=[
                    "text",
                    "frequency",
                    "category",
                    "gamma",
                    "repeat",
                    "recall",
                    "tnr",
                    "precision",
                    "sampling",
                ],
            ),
            "模拟稀有文本类别，每组四类，评价量以比例输入",
        ),
    }


def paper_examples(seed: int) -> dict:
    """Keep demonstration RNG streams independent of the original general gallery."""
    result = {}
    for i, factory in enumerate(
        (
            demo_points,
            demo_benchmarks,
            demo_robustness,
            demo_predictions,
            demo_recognition,
            demo_domains,
        )
    ):
        result.update(factory(np.random.default_rng(seed + 100 + i)))
    result["diversity"] = demo_diversity(np.random.default_rng(seed + 200))
    result.update(demo_distance_panels(seed + 2010))
    return result
