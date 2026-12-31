"""Batch-wise similarity ranks for the RankSim Figure 3 diagnostic."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata

from .data import require, validate
from .panels import complete, constant
from .style import Look

REGIMES = {"balanced": ("Vanilla",), "imbalanced": ("Vanilla", "RankSim")}


def rank_rows(similarity: np.ndarray) -> np.ndarray:
    """Compute one plus the count strictly greater, including self, per Eq. 1."""
    require(
        similarity.ndim == 2
        and similarity.shape[0] == similarity.shape[1]
        and np.isfinite(similarity).all(),
        "Expected a finite square similarity matrix",
    )
    return rankdata(-similarity.astype(float), axis=1, method="min")


def _vectors(series: pd.Series) -> np.ndarray:
    """Read one finite, nonzero JSON feature vector per sample."""
    rows = []
    for value in series:
        try:
            items = json.loads(value)
        except (ValueError, TypeError) as error:
            raise ValueError("Expected a JSON vector of features") from error
        require(
            isinstance(items, list)
            and len(items) > 0
            and all(type(v) in (int, float) for v in items),
            "Expected a nonempty list of feature values",
        )
        rows.append(items)
    require(len({len(v) for v in rows}) == 1, "Feature dimension changes within a batch")
    data = np.array(rows, dtype=float)
    norm = np.linalg.norm(data, axis=1)
    require(np.isfinite(norm).all() and np.all(norm > 0), "Cosine requires finite nonzero vectors")
    return data / norm[:, None]


def average_ranks(frame: pd.DataFrame) -> dict:
    """Sort each test batch by label, rank neighbors per row, then average matrices."""
    d = validate(frame, "regime model batch id target# vector", "regime model id")
    require(set(d.regime) == set(REGIMES), "Supply balanced and imbalanced groups separately")
    sizes = d.groupby(["regime", "model", "batch"]).size()
    size = int(sizes.iloc[0])
    require(
        sizes.nunique() == 1 and 2 <= size <= 512, "Use equal complete batches of 2 to 512 cases"
    )
    result = {"batch_size": size, "ties": "1 + number strictly greater", "regimes": {}}
    for name, models in REGIMES.items():
        block = d[d.regime == name]
        require(set(block.model) == set(models), f"Wrong model set for {name}")
        complete(block, "model id")
        for column in ("target", "batch"):
            constant(block, "id", column)
        summed = {key: np.zeros((size, size)) for key in ("Label", *models)}
        dimensions = {}
        for _, batch in block.groupby("batch"):
            ordered = batch.sort_values(["target", "id"])
            labels = ordered[ordered.model == "Vanilla"].target.to_numpy(float)
            summed["Label"] += rank_rows(-np.abs(labels[:, None] - labels[None, :]))
            for model in models:
                vec = _vectors(ordered[ordered.model == model].vector)
                require(
                    dimensions.setdefault(model, vec.shape[1]) == vec.shape[1],
                    "Use one feature dimension per model",
                )
                similarity = np.clip(vec @ vec.T, -1, 1)
                np.fill_diagonal(similarity, 1.0)
                summed[model] += rank_rows(similarity)
        n = int(block.batch.nunique())
        result["regimes"][name] = {
            "batches": n,
            "dimensions": dimensions,
            "ranks": {k: (matrix / n).tolist() for k, matrix in summed.items()},
        }
    return result


def plot_rank_matrices(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display two matched rank blocks with a shared color scale."""
    stats = average_ranks(frame)
    fig = plt.figure(figsize=(9.8, 2.55), layout="constrained")
    grid = fig.add_gridspec(1, 7, width_ratios=[1, 1, 0.04, 1, 1, 1, 0.069])
    divider = fig.add_subplot(grid[0, 2])
    divider.set_axis_off()
    divider.axvline(0.5, color=look.spec["muted"], ls=(0, (4, 4)), lw=0.8)
    cmap = (
        LinearSegmentedColormap.from_list("ranks", look.colors)
        if look.source_colors(kind)
        else look.heatmap()
    )
    for col, (regime, model) in zip(
        (0, 1, 3, 4, 5),
        (
            ("balanced", "Label"),
            ("balanced", "Vanilla"),
            ("imbalanced", "Label"),
            ("imbalanced", "Vanilla"),
            ("imbalanced", "RankSim"),
        ),
    ):
        ax = fig.add_subplot(grid[0, col])
        values = stats["regimes"][regime]["ranks"][model]
        im = ax.imshow(values, cmap=cmap, vmin=1, vmax=stats["batch_size"], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(model, fontsize=9, weight="bold")
        ax.set_xlabel("Ranking of Sʸ" if model == "Label" else "Ranking of Sᶻ", fontsize=8.5)
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[0, 6]))
    bar.ax.tick_params(labelsize=7, length=2)
    left, right = stats["regimes"].values()
    return (
        fig,
        (
            f"虚线左为均衡训练后的标签与基础表征，右为不均衡训练后的标签、基础表征与 RankSim 表征。"
            f"两组分别有 {left['batches']}、{right['batches']} 个测试批，每批 {stats['batch_size']} 个样本。"
            "各批按目标升序，标签用负绝对距离，特征用余弦相似度；含对角元素逐行降序排名，并列取最小名次，再按位置跨批平均。"
            "行列指排序位置而非固定年龄，颜色是名次而非相似度。"
        ),
        stats,
    )
