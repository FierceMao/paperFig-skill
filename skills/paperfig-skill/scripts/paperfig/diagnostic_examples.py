"""Independent seeded test fixtures for shift, regression and continual diagnostics."""

from __future__ import annotations

from itertools import product
import json

import numpy as np

from .continual import ARRIVALS, EXEMPLARS, LWS_SIZES, VARIANTS
from .domain_examples import example
from .incremental import CIL_SCENARIOS
from .rank_matrices import REGIMES
from .subpopulation import CHOICES, SHIFTS


def shift_examples(rng: np.random.Generator) -> dict:
    """Make training cells explicit, including absent pairs and unavailable metadata."""
    profiles, stages, gains = [], [], []
    methods = ("ERM", "GroupDRO", "JTT", "Mixup", "ReWeight", "CBLoss", "BSoftmax", "DFR", "CRT")
    for j, shift in enumerate(SHIFTS):
        for i in range((2, 3, 2, 3)[j]):
            dataset = f"{shift}-{i + 1}"
            counts = np.array(((140, 110), (90, 120)))
            if shift == "AI":
                counts[1] //= 5 * (i + 1)
            if shift == "SC":
                counts[0, 1] = counts[1, 0] = 3 + i * 17
            if shift == "CI":
                counts[:, 1] //= 5 * (i + 1)
            if shift == "AG":
                counts[0, 1] = 0
            if shift == "AG" and i in (0, 1):
                profiles.extend((dataset, "NA", k, 150, 40, "1") for k in range(2))
            else:
                for attr, label in product(range(2), repeat=2):
                    profiles.append((dataset, f"A{attr}", label, counts[attr, label], 20, ""))
            base = (68, 65.7, 47, 36)[j] + rng.normal(0, 3)
            for a, rep in enumerate(CHOICES):
                for b, rule in enumerate(CHOICES):
                    effect = (8 * (b > 0), 0.65 * (a > 0), 11 * (b > 0), -1.5 * (b > 0))[j]
                    stages.append(
                        (dataset, shift, rep, rule, base + effect + rng.normal(0, 1), "dataset")
                    )
            for k, method in enumerate(methods):
                delta = rng.normal((8, 0, 6, -1.3)[j], 4) if k else 0
                gains.append(
                    (dataset, shift, method, "wga", base + delta, "sd", rng.uniform(0.15, 2.7))
                )
    return {
        "shift_profile": example(
            profiles,
            "dataset attribute label train_n test_n unseen",
            "模拟 10 个数据集的类别与属性联合计数，两组的属性身份未提供",
        ),
        "worst_gain": example(
            gains,
            "dataset shift method measure score_pct error_type error_pp",
            "四类主导偏移，模拟训练与验证均无属性时，各方法平均最差组准确率及三次重复的标准差",
        ),
        "stage_balance": example(
            stages,
            "dataset shift representation classifier_rule wga_pct scope",
            "四类偏移，模拟每个数据集两阶段策略的九种组合",
        ),
    }


def _rank_examples(rng: np.random.Generator) -> tuple:
    """Build matched outputs for the same batch on different feature extractors."""
    rows = []
    for regime, models in REGIMES.items():
        for batch in range(12):
            for item in range(32):
                label = int(rng.integers(23, 64) if regime == "balanced" else rng.integers(0, 101))
                angle = label * 0.026
                for model in models:
                    noise = 0.48 if regime == "imbalanced" and model == "Vanilla" else 0.10
                    vector = np.array([np.sin(angle), np.cos(angle), 0.15]) + rng.normal(
                        0, noise, 3
                    )
                    rows.append(
                        (
                            regime,
                            model,
                            batch,
                            f"{batch}-{item}",
                            label,
                            json.dumps(vector.round(6).tolist()),
                        )
                    )
    return example(
        rows,
        "regime model batch id target vector",
        "模拟两个训练设置，按批提供测试目标和模型表征，每批 32 个样本",
    )


def regression_examples(rng: np.random.Generator) -> dict:
    """Use different baselines for the two zero-shot experiments."""
    dir_rows, rank_rows = [], []
    for target in range(101):
        n = 0
        if 16 <= target <= 41:
            n = int(3500 * np.exp(-0.5 * ((target - 25) / 4.4) ** 2))
        if 61 <= target <= 84:
            n = int(870 * np.exp(-0.5 * ((target - 66) / 4.6) ** 2))
        if n:
            added = float(rng.uniform(-1.4, 0.9) if n > 100 else rng.uniform(0.3, 2.0))
        else:
            added = (
                2.3 if 41 < target < 61 else 0.3 + 0.41 * min(abs(16 - target), abs(target - 84))
            )
            added += rng.normal(0, 0.76)
        if target in (0, 98):
            added += 7
        # Draw a positive residual error, then construct both signed contrasts.
        rank = 9 + 0.07 * abs(target - 40) + rng.uniform(0, 2.4)
        lds = rank + added * 0.7 + rng.normal(0, 0.4)
        vanilla = lds + added
        dir_rows.append((target, n, 50, vanilla * 50, lds * 50))
        rank_rows.append((target, n, 50, lds * 50, rank * 50))
    fields = "target train_n test_n baseline_abs proposed_abs"
    return {
        "dir_zero_gain": example(dir_rows, fields, "模拟逐岁目标，保留插值及外推区；基线 Vanilla"),
        "rank_zero_gain": example(
            rank_rows, fields, "模拟相同 SQINV 重加权，比较 LDS + FDS 与 RankSim"
        ),
        "rank_matrices": _rank_examples(rng),
    }


def continual_examples(rng: np.random.Generator) -> dict:
    """Keep stage, arrival rank and old-task cohort distinct."""
    sweep, scales, grads = [], [], []
    for i, scenario in enumerate(CIL_SCENARIOS):
        for method, variant, k, seen in product(
            ("EEIL", "LUCIR", "PODNet"), VARIANTS, EXEMPLARS, range(50, 101, 5)
        ):
            base = (55, 38, 30)[i] + (0, 4, 5)[("EEIL", "LUCIR", "PODNet").index(method)]
            effect = (3 if variant == "plus" else 0) + 1.6 * np.log2(k / 10)
            if method == "LUCIR" and k == 10 and i:
                effect -= 3.5
            sweep.append(
                (
                    scenario,
                    method,
                    variant,
                    k,
                    seen,
                    base + effect - 0.22 * (seen - 75) + rng.normal(0, 2),
                )
            )
    for name, sizes in LWS_SIZES.items():
        for idx, t in enumerate(np.repeat(np.arange(1, len(sizes) + 1), sizes), 1):
            scale = 1.13 + 0.082 * t + (0.21 if name == "Conventional" and t == 2 else 0)
            scales.append((name, f"C{idx}", idx, t, rng.normal(scale, 0.065)))
    for dataset, (stop, origins) in ARRIVALS.items():
        for origin in origins:
            for t in range(origin, stop + 1):
                delta = t - origin
                ratio = (
                    0.87 - 0.038 * origin
                    if t == origin and origin > 1
                    else 1.0 + 0.028 * delta + 0.05 * (origin - 1)
                )
                for cls in range(10):
                    neg = -rng.uniform(0.001, 0.005)
                    pos = -neg * rng.uniform(0.8, 1.2) * ratio
                    correct = round(100 * (0.48 * np.exp(-0.1 * delta) + rng.uniform(-0.1, 0.1)))
                    test = (correct, 100) if dataset == "CIFAR100" else ("", "")
                    grads.append((dataset, origin, t, f"{origin}-{cls}", pos, neg, *test))
    return {
        "exemplar_sweep": example(
            sweep,
            "scenario method variant exemplars seen accuracy_pct",
            "模拟每类保留 5、10、20 个样本时的阶段宏平均准确率",
        ),
        "lws_weights": example(
            scales,
            "scenario class index introduced scale",
            "模拟有序长尾与常规增量训练完成后的每类 LWS 系数",
        ),
        "task_gradients": example(
            grads,
            "dataset origin task class pos_mean neg_mean correct total",
            "模拟 Adam、回放容量 1000、每任务 10 个新类的有符号梯度均值及 CIFAR-100 测试计数",
        ),
    }


def diagnostic_examples(seed: int) -> dict:
    """Keep prior gallery families independent of these illustrative data."""
    rng = np.random.default_rng(seed + 779)
    return {**shift_examples(rng), **regression_examples(rng), **continual_examples(rng)}
