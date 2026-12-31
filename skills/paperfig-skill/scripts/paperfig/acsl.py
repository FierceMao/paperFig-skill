"""Frequency boundaries and evaluation windows in the ACSL analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, validate
from .lvis_growth import frequency_bins
from .panels import integers, panels, stroke
from .style import Look


def plot_image_tail(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show the transition across a user-declared head/tail boundary in image counts."""
    d = validate(frame, "class train_images# head_min#", "class")
    integers(d.train_images, 1)
    integers(d.head_min, 1)
    require(d.head_min.nunique() == 1, "Provide a single, predeclared head image threshold")
    d = d.sort_values(["train_images", "class"], ascending=[False, True])
    cutoff = int(d.head_min.iloc[0])
    head = int((d.train_images >= cutoff).sum())
    require(0 < head < len(d), "Need categories on both sides of the head threshold")
    x = np.arange(len(d))
    y = d.train_images.to_numpy(int)
    fig, ax = plt.subplots(figsize=(5, 2.85), layout="constrained")
    ax.axvspan(
        -0.5, head - 0.5, facecolor=look.color(0), alpha=look.spec["band_alpha"], label="Head"
    )
    ax.axvspan(
        head - 0.5,
        len(d) - 0.5,
        facecolor=look.color(1),
        alpha=look.spec["band_alpha"],
        label="Tail",
    )
    ax.plot(x, y, **stroke(look, 0, "Image count", marker=""))
    ax.axvline(
        head - 0.5, color=look.spec["ink"], ls=":", lw=1.1, label=f"Head: at least {cutoff} images"
    )
    ax.spines[["top", "right"]].set_visible(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.set(
        xlim=(-0.5, len(d) - 0.5),
        ylim=(0, y.max() * 1.12),
        xlabel="Sorted class index",
        ylabel="Training images per category",
    )
    ax.legend(loc="best", fontsize=7.6, frameon=True)
    return (
        fig,
        (
            f"按不同训练图像数降序排列，左侧为不少于 {cutoff} 张图像的 {head} 个类别，"
            f"右侧为其余 {len(d) - head} 类。分界两侧最近类别分别有 {y[head - 1]} 和 {y[head]} 张图像。"
            "此处界线由输入指定，仅用于检查硬分组附近的频次，不是 ACSL 学得的阈值。"
        ),
        {
            "class": d["class"].tolist(),
            "train_images": y.tolist(),
            "head_min": cutoff,
            "head": head,
            "border_images": [int(y[head - 1]), int(y[head])],
        },
    )


def plot_instance_thresholds(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use log10 values on a linear axis, never log10 of zero or double-log."""
    d = validate(frame, "dataset class train_instances#", "dataset class")
    integers(d.train_instances)
    require(d.dataset.nunique() == 2, "Use two training vocabularies for this comparison")
    stats = {}
    fig, ax = plt.subplots(figsize=(5.05, 3.12), layout="constrained")
    for i, (name, block) in enumerate(d.groupby("dataset", sort=False)):
        seen = block.loc[block.train_instances > 0].sort_values(
            ["train_instances", "class"], ascending=[False, True]
        )
        require(len(seen) >= 2, "Need at least two observed classes in each vocabulary")
        n = seen.train_instances.to_numpy(int)
        ax.plot(np.arange(len(n)), np.log10(n), label=name, **stroke(look, i, name, marker=""))
        stats[name] = {
            "class": seen["class"].tolist(),
            "instances": n.tolist(),
            "zero": block.loc[block.train_instances == 0, "class"].tolist(),
            "below": {str(t): int((n < t).sum()) for t in (50, 500)},
        }
    for i, t in enumerate((50, 500)):
        level = np.log10(t)
        ax.axhline(level, ls="--" if i else (0, (6, 5)), lw=1.0, color=look.color(i + 2))
        ax.annotate(
            f"{t} instances",
            xy=(0.975, level),
            xycoords=("axes fraction", "data"),
            ha="right",
            xytext=(0, 2.4),
            textcoords="offset points",
            fontsize=7.6,
            bbox={
                "boxstyle": "square,pad=0.07",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.spines[["top", "right"]].set_visible(True)
    ax.set(
        xlabel="Sorted category index",
        ylabel="Log10 instance count",
        ylim=(-0.09, max(3.5, ax.get_ylim()[1])),
    )
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    return (
        fig,
        (
            "两个训练集各自按实例总数降序，纵轴为总数的十进对数。虚线标出 50 和 500 个实例，"
            "低于阈值的已见类别数及零频类别另见审计。相同横坐标不意味着同一语义类，"
            "两条参考线不是按正图数划分的 LVIS 稀有类边界。"
        ),
        stats,
    )


def ap_windows(frame: pd.DataFrame) -> list[dict]:
    """Keep original index gaps for unevaluable categories; never convert -1 to AP=0."""
    d = validate(frame, "class position# train_images# baseline_ap# acsl_ap#", "class")
    integers(d.position)
    integers(d.train_images, 1)
    d = d.sort_values("position")
    require(
        d.position.is_unique and d.train_images.is_monotonic_decreasing,
        "Supply distinct positions in training-image order, not AP order",
    )
    for col in ("baseline_ap", "acsl_ap"):
        require((d[col].between(0, 1) | d[col].eq(-1)).all(), "Use [0,1] AP or -1 for unavailable")
    require(
        (d.baseline_ap.eq(-1) == d.acsl_ap.eq(-1)).all(),
        "Both methods need identical evaluation support",
    )
    groups = frequency_bins(d.train_images.to_numpy())
    windows = []
    for i, name in enumerate(("Frequent", "Common", "Rare")):
        block = d.loc[groups == 2 - i]
        require(
            2 <= len(block) <= 80 and np.all(np.diff(block.position) == 1),
            "Give 2-80 consecutive ranks in each frequency group, including missing AP",
        )
        available = block.baseline_ap.ne(-1)
        require(available.sum() >= 2, "Need at least two evaluable classes per window")
        diff = (block.acsl_ap - block.baseline_ap)[available]
        windows.append(
            {
                "group": name,
                "class": block["class"].tolist(),
                "position": block.position.astype(int).tolist(),
                "train_images": block.train_images.tolist(),
                "baseline": block.baseline_ap.astype(object).where(available, None).tolist(),
                "ACSL": block.acsl_ap.astype(object).where(available, None).tolist(),
                "n_evaluated": int(available.sum()),
                "mean_delta_pp": float(diff.mean() * 100),
            }
        )
    return windows


def plot_ap_windows(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw three explicitly selected windows at their reported absolute positions."""
    windows = ap_windows(frame)
    fig, axes = panels(3, 3, (3.08, 2.37), look, True)
    for i, (ax, block) in enumerate(zip(axes, windows)):
        for j, name in enumerate(("baseline", "ACSL")):
            values = np.asarray(block[name], float)
            good = np.isfinite(values)
            alone = good & ~np.r_[False, good[:-1]] & ~np.r_[good[1:], False]
            style = stroke(look, j, name, marker="")
            ax.plot(block["position"], values, label=name, **style)
            ax.scatter(
                np.asarray(block["position"])[alone], values[alone], color=style["color"], s=7
            )
        ax.set(xlabel="Sorted class index", ylabel="AP", ylim=(-0.025, 1.025))
        ax.set_title(f"({chr(97 + i)}) {block['group']}", fontsize=8.6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.legend(loc="best", frameon=True, fontsize=6.9)
    return (
        fig,
        (
            "按固定训练图像频次顺序截取常见类（超过 100 张）、中频类（11 至 100 张）、"
            "稀有类（1 至 10 张）三个窗口，两模型共享位置。未评估项留空，零 AP 保留。"
            "仅比较所选窗口，不能将曲线面积或窗口内均值解释成全组 AP。"
        ),
        {"windows": windows},
    )
