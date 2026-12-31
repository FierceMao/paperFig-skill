"""Small synthetic tables illustrating domain-specific data contracts."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .streams import SCENARIOS
from .vision import STEPS


def example(rows: list, columns: str, context: str) -> tuple:
    """Construct a named table with a separate demo context."""
    return pd.DataFrame(rows, columns=columns.split()), context


def label_examples(rng: np.random.Generator) -> dict:
    """Provide complete label incidence, soft probabilities and iteration logs."""
    labels, vector, logs, masses = [], [], [], []
    for classes in (80, 20):
        distribution = np.arange(1, classes + 1, dtype=float) ** -1.26
        for i in range(1800):
            present = rng.choice(
                classes, 1 + rng.poisson(1.1), replace=False, p=distribution / distribution.sum()
            )
            labels.extend((f"Text-{classes}", i, f"L{j:02}") for j in present)
    # Keep the larger logarithmic example independent of the other demo sequences.
    long_tail = np.random.default_rng(119)
    text = [(ds, i, label, "linear") for ds, i, label in labels if ds == "Text-80"]
    for i in range(7200):
        candidates = long_tail.zipf(1.37, size=4)
        for k in np.unique(candidates[candidates <= 450]):
            text.append(("Text-450", i, f"L{k:03}", "log_root4"))
    for j, stage in enumerate(("Original", "Unpruned", "Pruned")):
        for i in range(150):
            truth = i // 15
            probs = rng.dirichlet(np.linspace(0.7, 0.1, 10))
            probs[truth] += 1.8 + j
            if not j:
                probs[:2] += 0.5
            probs /= probs.sum()
            vector.extend((stage, i, str(truth), str(k), v) for k, v in enumerate(probs))
    for j, m in enumerate(("Cross-entropy", "Focal loss", "ASL")):
        for t in range(0, 5001, 50):
            p1 = np.clip(
                0.35 + (0.45 + 0.05 * j) * (1 - np.exp(-t / 1100)) + rng.normal(0, 0.007), 0, 1
            )
            p0 = 0.48 + (0.51 - 0.072 * j) * (1 - np.exp(-t / (55 + 300 * j)))
            logs.append((m, t, 26, 362, 26 * p1, 362 * (1 - p0)))
    for f in (10, 100, 200):
        n = np.geomspace(10000, 10000 / f, 100).round().astype(int)
        for j, m in enumerate(("Model A", "Model B", "Model C")):
            prob = n ** (0.46 - 0.14 * j) * (1.0 + 0.08 * np.sin(np.arange(100) * 0.1 + j))
            prob /= prob.sum()
            masses.extend((f, m, k, n[k], 2000, v * 2000) for k, v in enumerate(prob))
    return {
        "label_sampling": example(
            labels, "dataset id label", "两个模拟多标签训练集，按标签均匀再按实例均匀采样"
        ),
        "text_cooccurrence": example(
            text,
            "dataset id label encoding",
            "两份模拟语料，分别展示正文与附录的频数及着色尺度，仅列正标签",
        ),
        "soft_pseudo": example(
            vector, "stage id truth label probability", "同一批模拟未标注样本，真值只用于离线评分"
        ),
        "label_confidence": example(
            logs,
            "method iteration positives negatives sum_positive sum_negative",
            "模拟多标签训练日志，按标签位置而非图像数计数",
        ),
        "class_mass": example(
            masses,
            "factor method class train_n test_n score_sum",
            "模拟百类测试预测，三种训练不平衡因子",
        ),
    }


def evaluation_examples(rng: np.random.Generator) -> dict:
    """Use identical thresholds and matching cost settings across methods."""
    cost, skew = [], []
    for ds in range(12):
        prior = 0.08 + 0.02 * ds
        for j in range(7):
            for pcf in np.linspace(0.035, 0.965, 16):
                fn = ((1 - pcf) ** 1.62) * (0.43 + 0.23 * (ds % 3)) + 0.004 * j
                fp = pcf**1.56 * (0.5 + 0.14 * (ds % 4)) + 0.007 * j
                cost.append(
                    (
                        f"D{ds + 1}",
                        f"M{j + 1}",
                        prior,
                        pcf * (1 - prior) / ((1 - pcf) * prior),
                        1,
                        fn,
                        fp,
                    )
                )
    for j, m in enumerate(
        ("Baseline", "Random", "Proportion", "Resample", "Hard mining", "Reweight")
    ):
        for t, x in enumerate([0.9, 0.95, 0.98, 0.99, 0.995]):
            for r in range(10):
                mean = 0.013 + (0.009 - 0.0014 * j) * (1.95**t)
                skew.append((m, x, r, np.clip(rng.normal(mean, mean * 0.11), 0, 1)))
    y = (rng.random(160) < 0.16).astype(int)
    score = rng.normal(0.83 * y, 0.99)
    xy = rng.normal(0, 1, (620, 2))
    labels = np.where(
        (xy[:, 0] - 0.8 * xy[:, 1] > 0.55) & (rng.random(len(xy)) < 0.71), "minority", "majority"
    )
    cloud = pd.DataFrame(xy, columns=["x", "y"]).assign(role=labels, id=np.arange(len(xy)))
    return {
        "cost_curve": example(
            cost,
            "dataset method prior cost_fn cost_fp fnr fpr",
            "模拟二分类测试操作点，不同代价下分别训练或选阈值",
        ),
        "majority_error": example(
            skew,
            "method majority_share repeat error",
            "模拟二分类任务，十次重复，测试错误率以比例输入",
        ),
        "pr_gain": (
            pd.DataFrame({"id": np.arange(len(y)), "truth": y, "score": score}),
            "模拟二分类连续得分，正类为 1",
        ),
        "minority_field": (cloud, "同一二维模拟训练集，γ 以坐标原量纲给出"),
    }


def vision_examples(rng: np.random.Generator) -> dict:
    """Generate illustrative gradient, segmentation, open-set and error tables."""
    grads, seg, counts, gains = [], [], [], []
    n = np.geomspace(10000, 2, 280).round().astype(int)
    for j, m in enumerate(("Adjusted", "Baseline")):
        for t in STEPS:
            for k, count in enumerate(n):
                neg = rng.uniform(1, 5)
                ratio = max(
                    0.018,
                    (1.0 - (0.65 + 0.32 * j) * (k / len(n)) ** (2.0 - 1.32 * j))
                    * rng.normal(1, 0.16),
                )
                grads.append((m, t, k, count, neg * ratio, neg))
    for i in range(6):
        for t in range(100):
            tr = 0.23 + 0.69 * (1 - np.exp(-t / (13 + i))) + rng.normal(0, 0.008)
            val = 0.26 + 0.46 * (1 - np.exp(-t / 15)) + rng.normal(0, 0.018)
            seg.append(
                (
                    f"Loss {i + 1}",
                    t,
                    tr,
                    val,
                    0.32 / (1 + t * 0.23) + 0.01,
                    0.32 / (1 + t * 0.14) + 0.068 + rng.uniform(0, 0.018),
                )
            )
    for dataset, j in product(("Original", "Shifted"), range(3)):
        for k in range(10):
            p = (
                0.97
                - 0.38 * (k / 9) ** 2
                - 0.25 * (j == 0 and k > 6)
                - 0.2 * (dataset == "Shifted")
            )
            counts.append((dataset, f"Model {j + 1}", str(k), rng.binomial(130, p), 130))
    for i, train in enumerate([*np.geomspace(1200, 1, 260).round().astype(int), *([0] * 82)]):
        base = 0.72 if train > 100 else 0.5
        gains.append(
            (i, train, base, np.clip(base + rng.normal(0.1 if train else 0.018, 0.095), 0, 1))
        )
    return {
        "gradient_ratio": example(
            grads,
            "method step class train_n pos_abs neg_abs",
            "模拟检测训练日志，给出不重叠区间内正负梯度绝对量之和",
        ),
        "segmentation": example(
            seg,
            "method epoch train_miou val_miou train_loss val_loss",
            "六种模拟损失，记录训练及验证集指标",
        ),
        "class_accuracy": example(
            counts, "dataset method class correct total", "两个模拟测试任务，按相同类别顺序排列"
        ),
        "open_gain": example(
            gains,
            "class train_n base_f1 method_f1",
            "开放集示意，末尾为未见类，按真实细类的 F1 汇总",
        ),
    }


def shift_examples(rng: np.random.Generator) -> dict:
    """Separate supervised budgets, target distributions and fixed-size model sweeps."""
    anomalies, client, worst, bbse = [], [], [], []
    for i, r in product(range(8), range(3)):
        anomalies.append((f"D{i}", "Reference", "none", 0.0, r, rng.uniform(0.68, 0.76)))
        for group, m in product(["semi", "full"], range(6)):
            for frac in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]:
                score = (
                    0.59 + 0.24 * (1 - np.exp(-frac * 7)) + 0.019 * m + 0.055 * (group == "semi")
                )
                anomalies.append(
                    (
                        f"D{i}",
                        group[0].upper() + str(m + 1),
                        group,
                        frac,
                        r,
                        min(0.999, score + rng.normal(0, 0.05)),
                    )
                )
    for i in range(4):
        for t in range(1, 31 if i == 0 else 51):
            actual = rng.dirichlet(np.ones(10))
            estimate = actual + rng.uniform(0, 0.035 + 0.014 * i, 10)
            client.extend((f"D{i + 1}", t, c, estimate[c], a) for c, a in enumerate(actual))
    for title in ("Width", "Parameter count"):
        for i, size in enumerate(np.geomspace(1, 100 if title == "Width" else 10000, 25)):
            for phase, group in product(["train", "test"], range(4)):
                n = [3000, 2100, 150, 70][group]
                p = 0.3 * np.exp(-i / 6) + 0.023
                if group == 3 and phase == "test":
                    p = 0.25 + 0.5 * (1 - np.exp(-i / 12))
                worst.append((title + " sweep", title, size, phase, group, rng.binomial(n, p), n))
    for alpha, j in product([0.1, 1.0, 10.0], range(4)):
        for metric in ["mse", "accuracy"] if j != 3 else ["accuracy"]:
            for i, size in enumerate([500, 1000, 2000, 4000, 8000, 16000, 32000]):
                if j == 2 and size > 8000:
                    continue
                if metric == "mse":
                    m = (0.54 if j == 2 else 1.56) / (1 + alpha) / ((1.55 if j == 2 else 2.15) ** i)
                    width = (0.32 if j == 2 else 0.09) * m
                else:
                    m = 0.93 + 0.042 * (1 - np.exp(-i / 3)) - 0.028 * (j == 3) - 0.002 * j
                    width = 0.002 if j != 2 else 0.007
                bbse.append(
                    (
                        alpha,
                        size,
                        ["BBSE-hard", "BBSE-soft", "KMM", "Unweighted"][j],
                        metric,
                        m,
                        m - width,
                        m + width,
                        5 if j == 2 else 20,
                    )
                )
    return {
        "anomaly_labels": example(
            anomalies, "dataset method regime labeled repeat auroc", "8 个模拟数据集，三次独立重复"
        ),
        "federated_mix": example(
            client, "dataset round class estimate actual", "每轮模拟的估计与真实全局类别向量"
        ),
        "worst_group": example(
            worst,
            "dataset dimension size phase group errors total",
            "模拟互斥属性组，训练和测试分别统计",
        ),
        "label_shift": example(
            bbse,
            "alpha n method metric mean low high runs",
            "模拟的 MSE 与目标域准确率，区间仅示意，不是实验置信区间",
        ),
    }


def regression_examples(rng: np.random.Generator) -> dict:
    """Compare equal label support and distributions in two target dimensions."""
    coords = np.arange(100)
    n = sum(
        a * np.exp(-np.square((coords - b) / c))
        for a, b, c in [(380, 14, 3), (146, 22, 4), (422, 61, 4), (76, 81, 3)]
    )
    table = pd.DataFrame(
        {
            "bin": coords,
            "train_n": np.rint(n),
            "categorical_error": np.clip(15 * np.exp(-0.009 * n) + rng.normal(0, 2, 100), 0, 18),
            "continuous_error": 3.2 + np.sin(coords / 5) + 0.003 * (coords - 52) ** 2,
            "categorical_n": 80,
            "continuous_n": 80,
        }
    )
    surface = []
    test = rng.uniform(-3, 3, (650, 2))
    for j, name in enumerate(("Train", "Test", "Least squares", "Reweight", "Adjusted")):
        if j == 0:
            points = rng.normal(0, 0.76, test.shape)
        elif j == 1:
            points = test
        else:
            points = test * (0.46 + 0.25 * (j - 2)) + rng.normal(0, 0.18, test.shape)
        surface.extend((name, i, x, y) for i, (x, y) in enumerate(points))
    return {
        "label_error": (table, "模拟同频数标签；两列均为各标签的示例误差，单位随任务而异"),
        "target_surface": example(surface, "series id y1 y2", "模拟二维目标，三组预测共用测试 ID"),
    }


def stream_examples(rng: np.random.Generator) -> dict:
    """Simulate short ordered streams without training a streaming classifier."""
    predictions, local = [], []
    time = np.arange(1, 1001)
    for scenario, repeat in product(SCENARIOS, range(2)):
        change = 0.84 if scenario.endswith("high") else 0.49
        ramp = np.clip((time - 500) / (300 if scenario.startswith("gradual") else 1), 0, 1)
        truth = rng.random(1000) < 0.09 + change * ramp
        for j in range(4):
            rate = 0.24 + 0.5 * ramp + 0.07 * j
            correct = rng.random(1000) < np.where(truth, rate, 0.93 - 0.22 * ramp - 0.05 * j)
            pred = np.where(correct, truth, ~truth)
            predictions.extend(
                (scenario, f"M{j + 1}", repeat, int(t), int(y), int(p))
                for t, y, p in zip(time, truth, pred)
            )
    for kind, j, step, cls in product(
        ("Rare drift", "Split drift"), range(4), range(10000, 250001, 10000), range(5)
    ):
        drop = np.clip((step - 70000) / 30000, 0, 1)
        rec = 0.98 - drop * (0.91 - 0.13 * j) + 0.16 * max(0, step - 100000) / 150000
        local.append((kind, f"M{j + 1}", step, cls, np.clip(rec + rng.normal(0, 0.032), 0, 1)))
    return {
        "online_recall": example(
            predictions,
            "scenario method repeat step truth prediction",
            "模拟先预测后更新日志，每种情景两次运行，非原文 100 次",
        ),
        "stream_gmean": example(
            local, "scenario method step class recall", "五类模拟数据流，输入各检查点局部召回率"
        ),
    }


def domain_examples(seed: int) -> dict:
    """Avoid coupling later examples to random draws in other domains."""
    result = {}
    for j, factory in enumerate(
        (
            label_examples,
            evaluation_examples,
            vision_examples,
            shift_examples,
            regression_examples,
            stream_examples,
        )
    ):
        result.update(factory(np.random.default_rng(seed + 500 + j)))
    return result
