"""Pixel-frequency and lesion DSC diagnostics with explicit split boundaries."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import complete, integers, panels, stroke
from .style import Look

LOSSES = (
    {
        "gdl": "GDL",
        "gdl_boundary": "GDL + boundary",
        "gdl_boundary_3d": "GDL + 3D boundary",
        "gdl_hd": "GDL + Hausdorff",
    },
    {"distance": "Distance-weighted CE", "distance_boundary": "Distance-weighted CE + boundary"},
    {"focal": "Focal loss", "focal_boundary": "Focal loss + boundary"},
)
STRATEGIES = {
    "rebalance": "Rebalance",
    "constant_1": "Constant (1)",
    "constant_0001": "Constant (0.001)",
    "gdl": "GDL alone",
}


def dice_design(frame: pd.DataFrame, schedule: bool) -> pd.DataFrame:
    """Check one balanced trajectory for every dataset/loss or partition/schedule."""
    condition = "phase" if schedule else "dataset"
    arm = "strategy" if schedule else "loss"
    d = validate(frame, f"{condition} {arm} epoch# dsc#", f"{condition} {arm} epoch")
    integers(d.epoch)
    unit(d.dsc)
    require(d[condition].nunique() == 2, "Need both panels in the same experimental design")
    if schedule:
        require(set(d.phase) == {"train", "validation"}, "Use train and validation, never test")
    elif "split" in d:
        require(d.split.eq("validation").all(), "Use held-out validation DSC only")
    required = set(STRATEGIES) if schedule else {k for row in LOSSES for k in row}
    require(set(d[arm]) == required, "Wrong set of loss variants for the selected panel")
    complete(d, f"{condition} {arm} epoch")
    epochs = np.sort(d.epoch.unique())
    require(
        len(epochs) > 1 and epochs[0] in (0, 1) and np.all(np.diff(epochs) == 1),
        "Need consecutive epochs beginning at zero or one",
    )
    return d


def plot_dice(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw unchanged epoch sequences with no interpolation, smoothing or early selection."""
    schedule = kind == "dice_schedule"
    d = dice_design(frame, schedule)
    conditions = ["train", "validation"] if schedule else d.dataset.unique().tolist()
    variants = [STRATEGIES] if schedule else LOSSES
    fig, axes = panels(2 * len(variants), 2, (4.05, 2.59), look)
    trajectories = []
    shared = (min(0.30, d.dsc.min()), max(0.90, d.dsc.max())) if schedule else (0, 1)
    for r, labels in enumerate(variants):
        for c, name in enumerate(conditions):
            ax = axes[2 * r + c]
            block = d.loc[d.phase == name] if schedule else d.loc[d.dataset == name]
            for j, (arm, label) in enumerate(labels.items()):
                path = (
                    block.loc[block.strategy == arm] if schedule else block.loc[block.loss == arm]
                )
                path = path.sort_values("epoch")
                style = stroke(look, j, label, marker="", line="--" if schedule and j else "-")
                ax.plot(path.epoch, path.dsc, label=label, **style)
                trajectories.append({"condition": name, "variant": arm, "dsc": path.dsc.tolist()})
            ax.set(ylim=shared, xlim=(d.epoch.min(), d.epoch.max()), xlabel="Epoch", ylabel="DSC")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            if look.spec["grid"]:
                ax.grid(axis="y", lw=0.5)
            if r == 0:
                ax.set_title(name.capitalize() if schedule else name, fontsize=9.1, pad=3)
            ax.legend(
                loc="upper left" if schedule else "lower right",
                fontsize=6.8,
                frameon=True,
                borderpad=0.22,
                handletextpad=0.36,
                labelspacing=0.15,
                framealpha=0.91,
            )
    note = (
        "左为训练集，右为验证集。对照再平衡、两个常数权重和单独的 GDL。常数策略固定区域项，"
        "再平衡同步调节两项；仅绘制输入的轨迹，不从轮数反推权重。"
        if schedule
        else "每列为一个数据集的验证 DSC；从上到下分别以 GDL、距离加权交叉熵和焦点损失为基准。"
        "首行区分 2D、3D 边界项及 Hausdorff 项，3D 指距离图，不意味着网络改成 3D。"
    )
    return (
        fig,
        note
        + (
            "每点为一轮预先按相同口径汇总的前景 Dice 系数；不平滑、不用测试集选轮次。"
            "表中的跨训练汇总误差不能当作逐轮波动。"
        ),
        {
            "epochs": sorted(d.epoch.unique().astype(int).tolist()),
            "limits": [float(v) for v in shared],
            "trajectories": trajectories,
        },
    )


def pixel_distribution(frame: pd.DataFrame) -> dict:
    """Keep all classes in the pixel denominator, not just the selected tail classes."""
    d = validate(
        frame, "class short train_pixels# inset_order# baseline_iou_pct blv_iou_pct", "class"
    )
    integers(d.train_pixels, 1)
    integers(d.inset_order)
    require(
        6 <= len(d) <= 24 and d.short.is_unique and d.short.str.len().max() <= 6,
        "Use 6-24 classes and one unique short label of at most six characters per class",
    )
    d = d.sort_values(["train_pixels", "class"], ascending=[False, True])
    selected = d.loc[d.inset_order > 0].sort_values("inset_order")
    n = len(selected)
    require(
        2 <= n <= min(6, len(d) - 1) and selected.inset_order.tolist() == list(range(1, n + 1)),
        "Specify 2-6 distinct inset classes, ordered 1 to k; set all others to 0",
    )
    scores = {}
    for key in ("baseline_iou_pct", "blv_iou_pct"):
        x = pd.to_numeric(selected[key], errors="raise")
        require(x.between(0, 100).all(), "Every selected class needs two IoUs in [0,100]")
        other = d.loc[d.inset_order == 0, key]
        known = pd.to_numeric(other[other != "unreported"], errors="raise")
        require(known.between(0, 100).all(), "Use valid IoU or unreported outside the inset")
        scores[key] = x.to_numpy(float)
    total = sum(int(t) for t in d.train_pixels)
    return {
        "class": d["class"].tolist(),
        "short": d.short.tolist(),
        "valid_pixels": total,
        "pixel_pct": (100.0 * d.train_pixels / total).tolist(),
        "inset": selected["class"].tolist(),
        "inset_short": selected.short.tolist(),
        **{k: v.tolist() for k, v in scores.items()},
        "delta_pp": (scores["blv_iou_pct"] - scores["baseline_iou_pct"]).tolist(),
    }


def plot_pixel_tail(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Reserve sufficient height above every background bar covered by the inset."""
    stats = pixel_distribution(frame)
    fig, ax = plt.subplots(figsize=(6.62, 3.91), layout="constrained")
    shares = np.asarray(stats["pixel_pct"])
    n = len(shares)
    left = 0.375
    floor = max(shares[int(left * n) - 1 :]) if n > 3 else shares.max()
    ceiling = max(shares.max() * 1.12, floor / 0.22)
    ax.bar(np.arange(n), shares, width=0.52, color=look.color(0))
    ax.set(
        xlim=(-0.6, n - 0.4),
        ylim=(0, ceiling),
        xlabel="Category distribution",
        ylabel="Share of training pixels (%)",
    )
    rotate = max(map(len, stats["short"])) * n > 72
    ax.set_xticks(np.arange(n), stats["short"], rotation=42 if rotate else 0, fontsize=7.6)
    ax.spines[["top", "right"]].set_visible(True)
    inset = ax.inset_axes([left, 0.295, 0.594, 0.63])
    x = np.arange(len(stats["inset"]))
    highest = 0.0
    for i, (key, label) in enumerate((("baseline_iou_pct", "Baseline"), ("blv_iou_pct", "BLV"))):
        values = stats[key]
        highest = max(highest, max(values))
        bars = inset.bar(
            x + (i - 0.5) * 0.37,
            values,
            0.37,
            label=label,
            color=look.color(i + 1),
            hatch="//" if i and look.spec["palette"] == "mono" else None,
        )
        inset.bar_label(bars, fmt="%.1f", fontsize=6.6, padding=1)
    inset.set_xticks(x, stats["inset_short"], fontsize=7.1)
    inset.tick_params(axis="y", labelsize=7.3)
    inset.set_ylabel("Class IoU (%)", fontsize=7.8)
    inset.set_ylim(0, max(5, highest * 1.32))
    inset.spines[["top", "right"]].set_visible(True)
    inset.legend(
        loc="upper right", fontsize=6.9, frameon=True, ncol=2, borderpad=0.2, handlelength=1.3
    )
    return (
        fig,
        (
            "主图为按训练集有效像素数降序的类别占比，忽略标签不进入分母。内图仅列出预先指定类别，"
            "比较相同评估集上基线和 BLV 的逐类 IoU，非多类平均的 mIoU。"
            "插图的挑选不是所有尾类均获益的证据；差异按百分点记入审计。"
        ),
        stats,
    )
