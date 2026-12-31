"""Instance-center density maps on normalized coordinates, LVIS Figures 5 and 11."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .data import require, unit, validate
from .style import Look

BINS = 64
SIGMA = 1.6


def center_maps(frame: pd.DataFrame) -> dict:
    """Normalize per observed object and preserve boundary mass by reflection."""
    d = validate(frame, "dataset id center_x# center_y#", "dataset id")
    require(1 <= d.dataset.nunique() <= 4, "Use 1-4 datasets")
    unit(d.center_x)
    unit(d.center_y)
    result = {}
    for name, block in d.groupby("dataset", sort=False):
        # imshow takes rows (y) first; origin is the upper-left image corner.
        hist = np.histogram2d(block.center_y, block.center_x, bins=BINS, range=((0, 1), (0, 1)))[0]
        density = gaussian_filter(hist / len(block), sigma=SIGMA, mode="reflect") * BINS**2
        result[name] = {
            "n": len(block),
            "mean_x": float(block.center_x.mean()),
            "mean_y": float(block.center_y.mean()),
            "density": density.tolist(),
        }
    return result


def plot_centers(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use a common independent-of-sample-count scale without clipping any peak."""
    maps = center_maps(frame)
    n = len(maps)
    vmax = max(np.max(v["density"]) for v in maps.values())
    fig, axes = plt.subplots(
        1, n, squeeze=False, figsize=(2.01 * n + 1, 2.65), layout="constrained"
    )
    cmap = (
        LinearSegmentedColormap.from_list("centers", look.colors)
        if look.source_colors(kind)
        else look.heatmap()
    )
    for i, (ax, (name, record)) in enumerate(zip(axes[0], maps.items())):
        m = ax.imshow(
            record["density"],
            extent=(0, 1, 1, 0),
            origin="upper",
            interpolation="bilinear",
            vmin=0,
            vmax=vmax,
            cmap=cmap,
        )
        ax.set_title(name, pad=4, fontsize=8.5)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelleft=i == 0, labelsize=7.2, length=2)
        if i == 0:
            ax.set_ylabel("Normalized height")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.supxlabel("Normalized width", fontsize=9.1)
    bar = fig.colorbar(m, ax=list(axes[0]), shrink=0.78, pad=0.025, aspect=20)
    bar.set_label("Density", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    return (
        fig,
        (
            "图像左上角为原点，横纵坐标分别按宽高归一化。每个标注实例贡献一票，各数据集密度积分为 1，"
            "以共享的线性色阶比较。使用 64×64 网格及 1.6 格标准差的高斯平滑，边缘反射。"
            "坐标定义与带宽需随图报告；此图不代表每张图或每个类别的等权分布。"
        ),
        {"bins": BINS, "sigma_bins": SIGMA, "max_density": float(vmax), "maps": maps},
    )
