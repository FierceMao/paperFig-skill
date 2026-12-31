"""Original synthetic examples for cross-dataset and pixel-level comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from .region_overlay import encode_png


def _phantom(rng: np.random.Generator, index: int) -> tuple:
    """Create a textured mathematical phantom; no subject images or annotations."""
    y, x = np.mgrid[-1:1:96j, -1:1:112j]
    radius = np.hypot(x, y)
    texture = gaussian_filter(rng.normal(size=x.shape), 1.65)
    a = np.arctan2(y, x)
    r = np.hypot(x + 0.27 - index * 0.12, y - 0.06 * np.sin(index))
    gt = r < (0.43 - 0.058 * index) * (1 + 0.18 * np.cos((3 + index) * a) + 0.28 * texture)
    if index in (1, 2, 4):
        gt |= (x + 0.38) ** 2 + (y + 0.45) ** 2 < 0.012
    if index <= 1:
        signal = (
            0.83 - 0.51 * radius + 0.16 * texture + 0.075 * np.sin(6 * a + 8 * radius) + 0.16 * gt
        )
        image = np.dstack((signal, signal * 0.67 + 0.09 * np.sin(5 * y), signal * 0.42 + 0.05))
        image[radius > 0.97] = 0
    else:
        image = (
            0.34
            + 0.11 * np.cos(12 * radius)
            + 0.18 * texture
            + 0.1 * np.sin(8 * x + index)
            + 0.18 * gt
        )
        image[radius > 1.03] *= 0.3
    image = np.clip(255 * image, 0, 255).astype(np.uint8)
    first = np.roll(binary_dilation(gt, iterations=1 + index % 2), 3 + index, axis=0)
    second = np.roll(binary_erosion(gt, iterations=2 + index % 2), 2 - index, axis=1)
    third = np.roll(gt, 1 + index % 3, axis=0)
    last = np.roll(gt, 1 + (index == 2) * 3, axis=1)
    return image, gt, first, second, third, last


def _overlay_examples(rng: np.random.Generator) -> pd.DataFrame:
    """Encode images and masks through the same path as real inputs."""
    rows = []
    for i in range(5):
        group = "outline" if i < 2 else "fill"
        for j, arr in enumerate(_phantom(rng, i)):
            method = ["-", "-", "CE", "Dice", "DiceCE", "RCE"][j]
            role = ["image", "reference"][j] if j < 2 else "prediction"
            rows.append((f"C{i}", f"Phantom {i + 1}", group, role, method, encode_png(arr)))
    return pd.DataFrame(rows, columns="case label display role method png".split())


def region_examples(seed: int) -> dict:
    """Keep synthetic observations distinct from closed-form curves."""
    rng = np.random.default_rng(seed + 8676)
    collections = ["Set A", "Set B", "Set C", "Set D", "Set E", "Set F"]
    rows, violin, sweep = [], [], []
    losses = ["CE", "Dice", "DiceCE", "LogDiceCE", "RCE"]
    for j, dataset in enumerate(collections):
        lo = [86, 89, 48, 57, 76, 82][j]
        high = lo + 8
        for i, name in enumerate(losses):
            value = lo + rng.uniform(0.7, 5.1) + 0.46 * i
            rows.append((dataset, name, "validation", "Net A", value / 100, lo / 100, high / 100))
            if j < 5 and name != "LogDiceCE":
                for k, v in enumerate(rng.beta(value / 5, (100 - value) / 5, size=66 - j * 6)):
                    violin.append((dataset, name, "validation", "Net A", "subject", k, v))
    for j, dataset in enumerate(collections[:3]):
        for i, name in enumerate(["RCE (L1)", "RCE (KL)", "DBCE", "DiceCE", "LogDiceCE"]):
            for a in range(-3, 2):
                diff = [
                    2 * (a > 0),
                    6 * max(0, a),
                    5 * max(0, a + 3),
                    2 * max(0, a + 1),
                    max(0, a),
                ][i]
                score = [54, 89, 82][j] + rng.uniform(-1.1, 1.1) - diff
                sweep.append((dataset, name, "validation", "Net A", 10.0**a, score / 100))
    q = np.unique(
        np.r_[
            0.0,
            np.geomspace(1e-10, 0.01, 72),
            np.linspace(0.01, 0.99, 493),
            1.0 - np.geomspace(1e-10, 0.01, 72),
            0.1,
            1.0,
        ]
    )
    return {
        "region_penalties": (
            pd.DataFrame({"predicted": q, "target": 0.1}),
            "二分类前景比例的解析示例，无训练数据",
        ),
        "region_temperature": (
            pd.DataFrame(
                [(t, x) for t in [1, 5, 10, 20] for x in np.linspace(-5, 5, 501)],
                columns=["tau", "gap"],
            ),
            "二分类 logit 差的解析示例",
        ),
        "region_radar": (
            pd.DataFrame(rows, columns="dataset method phase network dsc low high".split()),
            "六个模拟任务，辐轴上下界分别给定，输入为比例",
        ),
        "region_lambda": (
            pd.DataFrame(sweep, columns="dataset method phase network weight dsc".split()),
            "模拟三组验证结果，使用固定的五个正权重",
        ),
        "dsc_violin": (
            pd.DataFrame(violin, columns="dataset method phase network unit case dsc".split()),
            "五组模拟数据，组内病例配对，各方法分数独立模拟",
        ),
        "mask_overlay": (
            _overlay_examples(rng),
            "五组数学仿体和人工变形的掩膜，不含患者图像或真实模型输出",
        ),
    }
