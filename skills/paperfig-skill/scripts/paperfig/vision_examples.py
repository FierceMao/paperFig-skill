"""Small, independent non-paper fixtures for the long-tail vision protocols."""

from __future__ import annotations

import json
import numpy as np

from .domain_examples import example
from .lvis_simulation import FRACTIONS, SIZES, TRIALS
from .segmentation_profiles import LOSSES, STRATEGIES


def inventory_examples(rng: np.random.Generator) -> dict:
    """Supply per-image ID lists, pixel areas and genuine rectangular assignment cases."""
    inventory, sizes, agreements = [], [], []
    for j, name in enumerate(("Set A", "Set B", "Set C", "Set D")):
        weights = np.arange(1, 471, dtype=float) ** (-1.04 - 0.18 * j)
        for image in range(1700):
            count = rng.poisson(4.3 - 0.55 * j)
            ids = rng.choice(len(weights), count, p=weights / weights.sum())
            inventory.append((name, image, json.dumps(sorted(set(ids.tolist())))))
        if j < 3:
            for k, value in enumerate(rng.beta(0.85 + j * 0.22, 5.6 - j, 7000)):
                sizes.append((name, k, round(value**2 * 480000), 480000))
    for image in range(450):
        a, b = rng.integers(1, 6), rng.integers(1, 6)
        if rng.random() < 0.73:
            b = a
        scores = rng.uniform(0, 0.25, (a, b))
        for pos in range(min(a, b)):
            scores[pos, pos] = rng.beta(6, 1.2) if rng.random() < 0.97 else 0.36
        agreements.append((image, "C", json.dumps(scores.round(4).tolist())))
    ranks = [
        (k, max(1, round(2500 / (1 + k) ** 1.2)), int(rng.random() < 0.35 / (1 + k / 30)))
        for k in range(620)
    ]
    first = [(i, c) for name, i, c in inventory if name == "Set A"]
    # More than 20k images are needed to preview both reference markers.
    collection = [[] for _ in range(27000)]
    for category, count in enumerate(np.geomspace(1900, 1, 310).astype(int)):
        for idx in rng.choice(len(collection), size=count, replace=False):
            collection[idx].append(category)
    fixed = [(i, json.dumps(ids, separators=(",", ":"))) for i, ids in enumerate(collection)]
    centers = [
        (name, i, x, y)
        for j, name in enumerate(("Set A", "Set B", "Set C", "Set D"))
        for i, (x, y) in enumerate(rng.beta(1.6 + j * 0.65, 1.6 + j * 0.65, (4200, 2)))
    ]
    return {
        "object_centers": example(
            centers, "dataset id center_x center_y", "四组模拟实例的图像内归一化中心"
        ),
        "image_cardinality": example(
            inventory, "dataset image classes", "四个模拟图像集，同类实例已去重"
        ),
        "mask_scale": example(
            sizes, "dataset id mask_area image_area", "模拟实例掩膜及整图像素面积"
        ),
        "instance_ranks": example(ranks, "class instances shared", "模拟类别与外部词表的对应关系"),
        "mask_agreement": example(
            agreements, "image class iou_matrix", "模拟两轮独立标注间的 IoU 矩阵"
        ),
        "category_growth": example(first, "image classes", "模拟标注图像集合，逐次重新分组"),
        "subset_mix": example(fixed, "image classes", "模拟训练图像集合，按全训练频次固定分组"),
    }


def evaluation_examples(rng: np.random.Generator, seed: int) -> dict:
    """Use toy summary-level APs here; simulate_lvis_ap.py draws the actual scores."""
    caps, gaussian = [], []
    for key, levels in (
        ("negative", (50, 100, 200, 500, 1000, 2000, 3000, 4000, 5000)),
        ("positive", (5, 10, 20, 40, 80, 160, 320, 640, 1280)),
    ):
        for i, cap in enumerate(levels):
            negative = key == "negative"
            center = 36.3 - 1.8 * (cap / 5000) if negative else 36.3 + 3.6 * np.exp(-0.48 * i)
            sd = 0.065 if negative else 1.15 * np.exp(-0.46 * i)
            for trial in range(1, 21):
                caps.append(
                    (
                        "Detector A",
                        key,
                        "all" if negative else str(cap),
                        cap if negative else 50,
                        trial,
                        round(rng.normal(center, sd), 3),
                    )
                )
    for i, f in enumerate(FRACTIONS):
        for n in SIZES:
            m = round(f * n)
            if not m:
                continue
            center = (0.63, 0.32, 0.09)[i] + 0.17 / np.sqrt(m)
            for j in range(TRIALS):
                ap = float(np.clip(rng.normal(center, 0.14 / np.sqrt(m)), m / (2 * n), 1))
                gaussian.append(("fixed", f, n, j + 1, m, round(ap, 6), seed))
    return {
        "evaluation_caps": example(
            caps,
            "detector vary max_pos max_neg trial ap_pct",
            "模拟同一批检测输出，改变评估图像上限",
        ),
        "mask_budget": example(
            [(900, 8.8), (2500, 13.1), (9000, 22.6), (28000, 29.7), (96000, 34.8)],
            "images ap_pct",
            "模拟不同训练集规模下的掩膜 AP",
        ),
        "ap_subset": example(
            gaussian,
            "design fraction size trial positives ap seed",
            "示例 AP 为占位数值，非高斯实验结果。运行 simulate_lvis_ap.py 从分数重新计算",
        ),
    }


def profile_examples(rng: np.random.Generator) -> dict:
    """Keep category ranks shared between methods and independent across vocabularies."""
    sizes, counts, windows, gradient, proposals, ratios = [], [], [], [], [], []
    for k in range(900):
        t = k / 899
        instances = max(1, round(6000 * np.exp(-7 * t) / (1 + 6 * t)))
        counts.append(("A", k, instances))
        if k < 570:
            counts.append(("B", k, max(1, round(10 ** (6 - 5.4 * (k / 569) ** 0.55)))))
        sizes.append((k, round(1 + 1110 * np.exp(-11 * t)), 100))
        grad = 0.008 * np.exp(-10 * t * t)
        gradient.append(
            (
                k,
                instances,
                33,
                grad + 0.00004 * rng.random(),
                0.75 * grad + 0.00018 * rng.random(),
                0.7 * grad + 0.00009 * rng.random(),
            )
        )
        score = 0.4 * (1 - t) ** 3 * rng.uniform(0.55, 1.45)
        proposals.append((k, instances, 21, 20, score * 20, 24, (score + 0.25 * t * (1 - t)) * 24))
        ratios.append(
            (
                k,
                instances,
                35,
                (1 - 0.93 * t**4) * rng.uniform(0.92, 1.08) * 90,
                90,
                (1 - 0.14 * t**9) * rng.uniform(0.96, 1.04) * 80,
                80,
            )
        )
    for index, (start, first, last) in enumerate(((0, 1500, 120), (400, 91, 26), (700, 10, 1))):
        for i, count in enumerate(np.linspace(first, last, 80).astype(int)):
            base = rng.beta(1.8, 0.9 + index) * 0.65
            if rng.random() < 0.19 * index:
                base = 0
            alt = min(1, base + rng.uniform(-0.02, 0.04) * (1 + index) ** 2)
            if i == 32 and index == 2:
                base = alt = -1
            windows.append((start + i, start + i, count, base, max(0, alt) if base != -1 else -1))
    return {
        "image_tail": example(sizes, "class train_images head_min", "模拟训练集正图数与预设硬边界"),
        "instance_thresholds": example(
            counts, "dataset class train_instances", "两个模拟训练词表的实例计数"
        ),
        "ap_windows": example(
            windows, "class position train_images baseline_ap acsl_ap", "模拟三个测试 AP 窗口"
        ),
        "weight_gradients": example(
            gradient,
            "class train_instances window positive_l2 negative_l2 eql_negative_l2",
            "模拟末层权重梯度范数均值",
        ),
        "positive_proposals": example(
            proposals,
            "class train_instances window baseline_n baseline_sum eql_n eql_sum",
            "模拟正提议数与正确类别概率之和",
        ),
        "logit_balance": example(
            ratios,
            "class train_instances window ce_pos ce_neg seesaw_pos seesaw_neg",
            "模拟整个训练期 logit 梯度总量",
        ),
    }


def segmentation_examples(rng: np.random.Generator) -> dict:
    """Make all variants observable at every epoch, without fabricating trial errors."""
    pixels, dice, schedules = [], [], []
    choices = [6, 7, 13, 15, 16, 18]
    for i in range(19):
        order = choices.index(i) + 1 if i in choices else 0
        main = round(rng.uniform(9, 53), 1)
        alt = round(main + rng.uniform(-2, 21), 1)
        pixels.append((f"Class {i}", f"C{i}", round(1e7 / (i + 1) ** 1.86), order, main, alt))
    for j, dataset in enumerate(("Dataset A", "Dataset B")):
        for variants in LOSSES:
            for k, label in enumerate(variants):
                for epoch in range(200):
                    v = 0.32 + 0.17 * j + (0.20 + 0.061 * (k % 3)) * (1 - np.exp(-epoch / 30))
                    dice.append(
                        (
                            dataset,
                            label,
                            epoch,
                            round(np.clip(rng.normal(v, 0.065 / (1 + epoch / 45)), 0.05, 1), 4),
                        )
                    )
    for j, phase in enumerate(("train", "validation")):
        for i, arm in enumerate(STRATEGIES):
            for epoch in range(200):
                v = (
                    0.35
                    + (0.32 - 0.033 * i) * (1 - np.exp(-epoch / 65))
                    - 0.045 * i * j * (epoch / 200)
                )
                schedules.append(
                    (
                        phase,
                        arm,
                        epoch,
                        round(np.clip(rng.normal(v, 0.017 + 0.015 * j), 0.3, 0.9), 4),
                    )
                )
    return {
        "pixel_tail": example(
            pixels,
            "class short train_pixels inset_order baseline_iou_pct blv_iou_pct",
            "模拟 19 类的训练像素和固定验证集 IoU",
        ),
        "validation_dice": example(
            dice, "dataset loss epoch dsc", "模拟两组验证集前景 DSC 的训练轨迹"
        ),
        "dice_schedule": example(
            schedules, "phase strategy epoch dsc", "模拟单一实验下的训练与验证 DSC"
        ),
    }


def vision_specific_examples(seed: int) -> dict:
    """Create all vision-specific fixtures with independent, reproducible streams."""
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    return {
        **inventory_examples(rng[0]),
        **evaluation_examples(rng[1], seed),
        **profile_examples(rng[2]),
        **segmentation_examples(rng[3]),
    }
