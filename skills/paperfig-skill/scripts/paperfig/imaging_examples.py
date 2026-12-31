"""Independent, synthetic examples of aggregation and metric counterexamples."""

from __future__ import annotations

import numpy as np
import pandas as pd
from .metric_conventions import PRESENCE


def _grid(**masks: np.ndarray) -> pd.DataFrame:
    """Store every pixel, including true negatives, on a common coordinate grid."""
    r, c = np.indices(next(iter(masks.values())).shape)
    return pd.DataFrame(
        {"row": r.ravel(), "col": c.ravel(), **{k: m.astype(int).ravel() for k, m in masks.items()}}
    )


def _mask_examples() -> dict:
    """Use original discrete geometries, not the patients or figures in the paper."""
    y, x = np.indices((15, 15))
    block = (y >= 2) & (y < 11) & (x >= 1) & (x < 8)
    small = (x == 12) & (y == 4) | (x >= 11) & (x < 13) & (y == 10)
    high = block & (y < 10)
    all_hits = ((y >= 3) & (y <= 11) & (x < 9)) | small
    square = (x >= 4) & (x <= 10) & (y >= 4) & (y <= 10)
    perimeter = square & ((x == 4) | (x == 10) | (y == 4) | (y == 10))
    other = square & (((x >= 6) & (x <= 8)) | ((y == 7) & (x != 4)))
    remote = (x == 2) & (y == 1)
    center = (x >= 9) & (x <= 12) & (y >= 9) & (y <= 12)
    scales = []
    for label, length in (("large", 7), ("small", 2)):
        area = (x >= 2) & (x < 2 + length) & (y >= 2) & (y < 2 + length)
        a = area.copy()
        a[2, 2] = False
        b = a.copy()
        b[3, 2] = False
        scales.append(_grid(reference=area, first=a, second=b).assign(size=label))
    return {
        "mask_hits": (
            _grid(reference=block | small, first=high, second=all_hits),
            "合成网格：以不同大小的三个目标对照对象覆盖和像素重叠",
        ),
        "mask_edges": (
            _grid(reference=square, first=perimeter, second=other),
            "合成网格：同面积缺失在几何位置上不同",
        ),
        "mask_size": (
            pd.concat(scales, ignore_index=True),
            "两种模拟区域面积，控制预测间只改变一个像素",
        ),
        "mask_artifact": (
            _grid(reference=center | remote, prediction=center, flag=remote),
            "模拟一个离群标注点，像素间距为 1，不含患者数据",
        ),
    }


def _confidence(rng: np.random.Generator) -> pd.DataFrame:
    """Draw labels conditional on the stated probabilities, not on a target ECE."""
    groups = []
    for n in [100, 1000, 10000]:
        p = rng.uniform(0.5, 1, n)
        groups.append(
            pd.DataFrame(
                {"n": n, "id": np.arange(n), "confidence": p, "correct": rng.binomial(1, p)}
            )
        )
    return pd.concat(groups, ignore_index=True)


def imaging_examples(seed: int) -> dict:
    """Use a dedicated stream and anonymized subject numbers throughout."""
    rng = np.random.default_rng(seed + 5779)
    results = _mask_examples()
    results["rare_matrix"] = (
        pd.DataFrame([(27, 9, 1630, 48334)], columns=["tp", "fn", "fp", "tn"]),
        "固定阈值下的模拟混淆矩阵，正类为稀有目标",
    )
    results["ece_size"] = (_confidence(rng), "模拟正确性按置信度作伯努利抽样，三个规模的样本独立")
    results["empty_cases"] = (
        pd.DataFrame(PRESENCE, columns=["tp", "fp", "fn"]),
        "枚举三种匹配计数的八个有无组合，非研究对象记录",
    )
    rows = []
    for i, (n, mean) in enumerate([(94, 0.91), (32, 0.48), (15, 0.53), (23, 0.44), (37, 0.8)]):
        for j in range(n):
            rows.append((f"S{i + 1}", j, 1, rng.beta(mean * 18, (1 - mean) * 18)))
    results["patient_means"] = (
        pd.DataFrame(rows, columns=["patient", "image", "count", "dice"]),
        "五个模拟个体，不同的观测数与平均分割重叠",
    )
    rows = []
    for i, (n, a, b) in enumerate([(154, 6, 1.7), (118, 5, 2.0), (126, 8, 1.3), (72, 1.6, 28)]):
        rows.extend((f"S{i + 1}", j, v) for j, v in enumerate(rng.beta(a, b, n)))
    results["patient_dots"] = (
        pd.DataFrame(rows, columns=["patient", "image", "value"]),
        "四个模拟个体，右图按来源标出同一批指标",
    )
    rows = [
        ("reference", "A", 0.08, 0.14, 0.23, 0.23, 0, "-"),
        ("reference", "B", 0.7, 0.08, 0.18, 0.19, 0, "-"),
        ("reference", "C", 0.62, 0.67, 0.25, 0.22, 0, "-"),
        ("reference", "D", 0.4, 0.44, 0.17, 0.13, 0, "-"),
        ("prediction", "p1", 0.12, 0.1, 0.21, 0.23, 0.96, "A"),
        ("prediction", "p2", 0.03, 0.57, 0.22, 0.21, 0.89, "-"),
        ("prediction", "p3", 0.58, 0.62, 0.25, 0.21, 0.76, "C"),
        ("prediction", "p4", 0.31, 0.72, 0.17, 0.19, 0.76, "-"),
        ("prediction", "p5", 0.65, 0.12, 0.18, 0.23, 0.56, "B"),
    ]
    results["ap_ties"] = (
        pd.DataFrame(rows, columns="role id x y width height score match".split()),
        "自设框及预先判定的匹配关系，同分项保持 CSV 顺序",
    )
    rows = [("A", 0, 0, 0, 0, 0), ("B", 1, 1, 1, 0, 0), ("C", 2, 0, 1, 4, 1), ("D", 1, 1, 1, 0, 0)]
    results["grade_cost"] = (
        pd.DataFrame(rows, columns="id truth first second cost_first cost_second".split()),
        "模拟三级有序任务，预先设定跨两级误判代价 4、一级 1，单位为示例损失",
    )
    return results
