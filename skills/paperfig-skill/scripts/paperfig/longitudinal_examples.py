"""Independent synthetic inputs for recommendation, stream and text examples."""

from __future__ import annotations

import numpy as np

from .domain_examples import example
from .generation_quality import CIFAR10, OMEGA, TAU

DATASETS = ("Kwai", "Douban", "Tencent")


def _items(rng: np.random.Generator) -> dict:
    """Build paired catalogs, time windows and ranked recommendation lists."""
    drift, shares, overlap = [], [], []
    items = np.arange(520)
    for j, name in enumerate(DATASETS):
        # Overlapping and window-specific items create drift without relabeling IDs.
        for t in range(1, 11):
            center = 70 + (32 - j * 5) * t
            base = np.exp(-(((items - center) / 63) ** 2))
            counts = rng.poisson(
                (base + 0.013) * rng.lognormal(0, 1.32 - 0.17 * j, items.size) * 110
            )
            drift.extend((name, t, i, int(y)) for i, y in enumerate(counts))
        freq = (53000 / (items + 17.0) ** (0.82 + 0.09 * j)).astype(int)
        for m, method in enumerate(("BPRMF", "DICE", "PD")):
            weights = freq.astype(float) ** (1.6, 1.28, 1.13)[m]
            if m == 1:
                weights *= np.exp(-(((items - 115) / 152) ** 2)) * np.minimum(1, (items + 2) / 77)
            rc = rng.multinomial(50000, weights / weights.sum())
            shares.extend((name, method, i, int(freq[i]), int(rc[i])) for i in items)
    for u in range(48):
        pop = rng.permutation(50)
        for method, proportion in (
            ("ItemPop", 1.0),
            ("MF", 0.39),
            ("IPS", 0.15),
            ("CausE", 0.37),
            ("DICE", 0.11),
            ("DICE-int", 0.01),
            ("DICE-con", 0.73),
        ):
            ranking = (
                pop
                if method == "ItemPop"
                else np.where(
                    rng.random(50) < proportion, rng.permutation(50), rng.permutation(460)[:50] + 50
                )
            )
            overlap.extend((u, method, k, int(item)) for k, item in enumerate(ranking, 1))
    return {
        "item_drift": example(
            drift,
            "dataset stage item interactions",
            "三个模拟物品库的十个等时长阶段，未出现的物品计零",
        ),
        "recommendation_rate": example(
            shares,
            "dataset method item train_n recommended",
            "三个模拟数据集，同一训练物品集，每种方法共推荐五万个位置",
        ),
        "item_overlap": example(
            overlap,
            "user method rank item",
            "48 个模拟用户在同一候选协议下的 Top-50 列表，含热门基准",
        ),
    }


def _streams(rng: np.random.Generator) -> dict:
    """Produce aligned, nonstationary stream observations with a short warm-up."""
    rows = []
    for j, (dataset, size) in enumerate((("Weather", 1800), ("PAKDD", 2300), ("Tweet", 1250))):
        steps = np.arange(1, size + 1)
        truth = rng.binomial(1, [0.28, 0.14, 0.21][j], size)
        for method in ("OOB", "PAUC-PH+OOB", "ESOS-ELM"):
            offset = {"OOB": 0.0, "PAUC-PH+OOB": 0.016, "ESOS-ELM": -0.18}[method]
            level = 0.56 + 0.10 * np.sin(steps / 220) + offset
            if j == 2:
                level -= 0.2 * steps / size
            for repeat in range(4):
                prediction = np.where(rng.random(size) < level, truth, 1 - truth)
                rows.extend(
                    (dataset, method, repeat, int(k), int(truth[k - 1]), int(prediction[k - 1]))
                    for k in steps[round(0.02 * size) :]
                )
    return {
        "decayed_gmean": example(
            rows,
            "dataset method repeat step truth prediction",
            "三条模拟数据流，排除前 2% 的预热段，每法四次独立模拟，不是原论文百次结果",
        )
    }


def longitudinal_examples(seed: int) -> dict:
    """Use training frequencies for label strata, never the test relevance values."""
    rng = np.random.default_rng(seed + 803)
    result = _items(rng)
    result.update(_streams(rng))
    counts = np.r_[np.round(18000 / (1 + np.arange(8200) / 21) ** 1.55), np.zeros(9500)]
    result["label_inventory"] = example(
        list(enumerate(counts.astype(int))), "label count", "模拟语料与完整词表，保留零频标签"
    )
    labels = np.arange(520)
    train = np.r_[rng.integers(1, 6, 500), np.zeros(10), np.full(10, 20)]
    truth = rng.random((50, len(labels))) < 0.005
    rows = []
    for method, signal in (
        ("ACNN", 0.61),
        ("CNN", 0.16),
        ("ZACNN", 0.95),
        ("ZAGCNN", 1.08),
        ("Match-CNN", 0.25),
    ):
        scores = rng.normal(size=truth.shape) + truth * signal
        rows.extend(
            (doc, method, int(k), int(train[k]), int(truth[doc, k]), float(value))
            for (doc, k), value in np.ndenumerate(scores)
        )
    result["fewshot_recall"] = example(
        rows,
        "doc method label train_n truth score",
        "模拟多标签文档、训练标签频次和留出预测分数，保留组外标签以核查分组",
    )
    return result


def quality_examples(seed: int) -> dict:
    """Make synthetic evaluation logs without creating images or fitting generators."""
    rng = np.random.default_rng(seed + 933)
    gain, weight, guidance, classes, progress = [], [], [], [], []
    for k in range(100):
        baseline = 33 + 0.72 * k + rng.normal(0, 3.1)
        delta = 2.3 + 0.1 * k + rng.normal(0, 5 + k * 0.19)
        gain.append((k, int(500 * 0.01 ** (k / 99)), baseline, max(2, baseline - delta)))
    for ratio in TAU:
        weight.append(
            (ratio, 10000, 7.6 + 1.25 * (ratio - 1) ** 2 / 2, 12.1 - 0.22 * (ratio - 0.8) ** 2)
        )
    for j, method in enumerate(("DDPM", "CBDM")):
        for w in OMEGA:
            fid = 9 - j + 4.5 * (w - 0.85 - 0.55 * j) ** 2 + rng.normal(0, 0.12)
            score = 13.6 - (3.8 + 1.6 * j) * (1 - w / 2) ** (2 - j * 0.7)
            guidance.append((method, w, 10000, fid, score))
    for j, method in enumerate(("DDPM", "CBDM", "T2H", "CORAL")):
        for k, label in enumerate(CIFAR10):
            y = [24, 16, 27, 42, 31, 39, 38, 35, 42, 64][k]
            classes.append((method, label, 5000, 5000, y - j * 0.27 * k + rng.normal(0, 1.4)))
    for j, method in enumerate(("StyleGAN2-ADA", "+ GSR", "+ NoisyTwins", "+ UTLO")):
        for step in range(0, 40000000, 2000000):
            t = step / 1e6
            value = (
                22
                + 15 * np.exp(-t / 4)
                + (0.035, 0.028, 0.009, 0)[j] * max(t - 8, 0) ** 2
                + rng.normal(0, 0.58)
            )
            progress.append((method, step, value, "FS-01", 500))
    return {
        "fid_gain": example(
            gain,
            "class_index train_n ddpm_fid cbdm_fid",
            "模拟的 100 类 FID，两方法共用同一类别次序与评估协议",
        ),
        "diffusion_weight": example(
            weight,
            "tau_ratio generated_n fid inception",
            "五个模拟正则化倍率的 FID 与 Inception Score",
        ),
        "guidance_curve": example(
            guidance,
            "method omega generated_n fid inception",
            "同一模拟生成评估预算，11 个引导强度",
        ),
        "fid_by_class": example(
            classes,
            "method label real_n generated_n fid",
            "模拟 CIFAR10-LT 条件生成的逐类 FID，尾首训练样本比 0.001",
        ),
        "fid_progress": example(
            progress,
            "method reals fid_fs subset real_per_class",
            "模拟的 CIFAR100-LT 少样本子集联合 FID，固定 FS-01",
        ),
    }
