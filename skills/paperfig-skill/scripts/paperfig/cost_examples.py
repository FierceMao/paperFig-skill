"""Artificial confusion counts and paired predictions for the cost-curve atlas."""

from __future__ import annotations

import numpy as np

from .domain_examples import example


def cost_examples(seed: int) -> dict:
    """Keep classifier margins fixed while altering their joint error counts."""
    rng = np.random.default_rng(seed + 761)
    hull = []
    for i, (fp, fn) in enumerate(
        (
            (0, 100),
            (4, 77),
            (14, 55),
            (25, 38),
            (38, 25),
            (55, 14),
            (77, 4),
            (88, 1),
            (95, 0),
            (100, 0),
        )
    ):
        hull.append((f"D{i}", 100 - fn, fn, fp, 100 - fp))
    sample = []
    for i, ratio in enumerate((0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10)):
        for mode in ("over", "under"):
            if mode == "over":
                fp, fn = 260 + i * i, 235 + (10 - i) ** 2
            else:
                fp, fn = (
                    (0, 1000),
                    (29, 943),
                    (90, 851),
                    (224, 616),
                    (217, 330),
                    (246, 277),
                    (303, 245),
                    (491, 136),
                    (719, 90),
                    (912, 41),
                    (1000, 0),
                )[i]
            sample.append((mode, ratio, 0.534, 1000 - fn, fn, fp, 1000 - fp))
    paired = []
    for truth, errors_a, errors_b in ((0, 6, 8), (1, 2, 8)):
        n = 20 if truth == 0 else 40
        ids = rng.permutation(n)
        for j, sample_id in enumerate(ids):
            first = truth ^ int(j < errors_a)
            for name, second_error in (
                ("Shared errors", j < errors_b),
                ("Disjoint errors", j >= n - errors_b),
            ):
                paired.append(
                    (name, f"{truth}-{sample_id:02d}", truth, first, truth ^ int(second_error))
                )
    return {
        "roc_envelope": example(
            hull, "candidate tp fn fp tn", "模拟的 10 个固定决策点，同一批正负各 100 个测试样本"
        ),
        "sampling_cost": example(
            sample,
            "sampling ratio prior tp fn fp tn",
            "模拟过采样与欠采样，各 11 个训练比例；部署正类先验另给",
        ),
        "cost_interval": example(
            [(17, 3, 4, 6, 100)],
            "tp fn fp tn draws",
            "模拟的单个分类器，正类 20 个、负类 10 个；100 次仅用于说明",
        ),
        "cost_difference": example(
            paired,
            "scenario id truth first second",
            "两组模拟预测，两个分类器各自的误报数和漏报数保持不变，仅错误重合程度不同",
        ),
    }
