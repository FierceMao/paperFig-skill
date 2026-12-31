"""Distribution, controlled perturbation and runtime labels in the CLIMB study."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .layout import log_ticks
from .panels import complete, constant, integers, ordered, panels, stroke
from .style import Look

FACTORS = {
    "noise": ("Noise Ratio (%)", [0, 10, 20, 30, 40, 50]),
    "missing": ("Missing Ratio (%)", [0, 10, 20, 30, 40, 50]),
    "imbalance": ("Imbalance Level (%)", [100, 200, 300, 400, 500]),
}
BRANCHES = {
    "Undersample": ["RUS", "CC", "IHT", "NM"],
    "Cleaning": ["TL", "ENN", "RENN", "AKNN", "OSS"],
    "Oversampling": ["ROS", "SMT", "BSMT", "SSMT", "ASYN"],
    "Undersample Ensemble": ["SPE", "BC", "BRF", "EE", "UBS"],
    "Oversample Ensemble": ["OBS", "SMBS", "OBA", "SMBA"],
    "CostSensitive": ["CS", "AdaC", "AdaBS", "AsyBS"],
}


def strata(ratios: pd.Series) -> np.ndarray:
    """Use the lower-inclusive IR thresholds printed in CLIMB Table 2."""
    require((ratios > 2).all(), "CLIMB requires IR > 2")
    return np.searchsorted([5.0, 10.0, 50.0], ratios.to_numpy(), side="right")


def plot_inventory(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Summarize individual datasets with fixed counts and nine log-width bins."""
    d = validate(frame, "dataset samples# features# ir# target", "dataset")
    integers(d.samples, 1)
    integers(d.features, 1)
    require(set(d.target) <= {"Binary", "Multiclass"}, "Expected Binary or Multiclass")
    require((d.samples >= d.ir + 1 - 1e-8).all(), "Inconsistent sample count and imbalance ratio")
    groups = np.bincount(strata(d.ir), minlength=4)
    targets = d.target.value_counts().reindex(["Binary", "Multiclass"], fill_value=0)
    fig, axes = panels(4, 4, (2.33, 2.42), look)
    info = {
        "datasets": len(d),
        "ir_counts": groups.tolist(),
        "mean_ir": float(d.ir.mean()),
        "targets": targets.to_dict(),
    }
    style = {
        "color": look.color(0),
        "edgecolor": look.spec["ink"],
        "linewidth": 0.48,
        "alpha": 0.75,
    }
    for ax, key, label, places in zip(
        axes, ["samples", "features"], ["#Samples", "#Features"], [0, 2]
    ):
        v = d[key].to_numpy()
        require(v.min() < v.max(), f"Need variation in {key} for logarithmic bins")
        edges = np.geomspace(v.min(), v.max(), 10)
        counts, edges, _ = ax.hist(v, bins=edges, **style)
        ax.set_xscale("log")
        log_ticks(ax.xaxis, dense=v.max() / v.min() < 8)
        ax.set_xlabel(f"{label}\n(Avg. {v.mean():,.{places}f})")
        info[key] = {
            "counts": counts.astype(int).tolist(),
            "edges": edges.tolist(),
            "mean": float(v.mean()),
        }
    axes[0].set_ylabel("#Datasets")
    axes[2].bar(range(4), groups, width=1, **style)
    axes[2].set_xticks(
        range(4),
        ["Low\n(2,5)", "Mid\n[5,10)", "High\n[10,50)", "Extreme\n[50, inf)"],
        fontsize="x-small",
    )
    axes[2].set_xlabel(f"Imbalance Ratio\n(Avg. {d.ir.mean():.1f})")
    axes[3].bar(targets.index, targets, width=1, **style)
    axes[3].set_xlabel("Target Type")
    for ax in axes:
        ax.tick_params(length=2.4, pad=2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        if look.spec["grid"]:
            ax.grid(axis="y", linestyle="--", color=look.spec["grid_color"])
    return (
        fig,
        (
            "每个数据集计一次。样本数与特征数采用九个等对数宽度的区间；最后一个区间包含最右端点。"
            "不平衡率取最大类与最小类之比，按表 2 的分组规则，恰为 10 时归入高不平衡组。"
        ),
        info,
    )


def perturbation_means(frame: pd.DataFrame) -> tuple[dict, dict, int]:
    """Average a single complete baseline and matched methods, one factor at a time."""
    d = validate(frame, "dataset family method factor level# auprc#", "dataset method factor level")
    unit(d.auprc)
    constant(d, "method", "family")
    require(set(d.factor) == set(FACTORS), "Expected noise, missing and imbalance")
    require(
        "Base" in set(d.method) and (d.family.eq("Base") == d.method.eq("Base")).all(),
        "Use one shared Base series",
    )
    families = ordered(d[d.method != "Base"], "family")
    require(len(families) == 6, "Use six method families besides Base")
    groups = {family: ordered(d[d.family == family], "method") for family in families}
    require(all(1 <= len(ms) <= 5 for ms in groups.values()), "Use one to five methods per family")
    means = {}
    for factor, (_, levels) in FACTORS.items():
        block = d.loc[d.factor == factor]
        require(set(block.level) == set(levels), f"Unexpected {factor} levels")
        require(
            block.dataset.nunique() == d.dataset.nunique()
            and block.method.nunique() == d.method.nunique(),
            f"Unpaired datasets or methods for {factor}",
        )
        complete(block, "dataset method level")
        values = block.groupby(["method", "level"]).auprc.mean().unstack()[levels]
        means[factor] = {m: row.tolist() for m, row in values.iterrows()}
    return groups, means, d.dataset.nunique()


def plot_robustness(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep all 18 panels separate and display the baseline once in each panel."""
    groups, means, n = perturbation_means(frame)
    aggregate = frame.dataset.astype(str).str.strip().eq("published_mean")
    require(
        not aggregate.any() or aggregate.all(), "Do not mix published averages and dataset scores"
    )
    scope = (
        "各点为已发表的汇总均值，未恢复逐数据集或逐折结果"
        if aggregate.all()
        else f"每点为 {n} 个配对数据集的等权平均 AUPRC"
    )
    fig, axes = plt.subplots(3, 6, figsize=(13.45, 6.96), layout="constrained")
    dashes = [
        "-",
        (0, (4, 1.5)),
        ":",
        (0, (3, 1.25, 1.5, 1.25)),
        (0, (5, 1, 1, 1)),
        (0, (3, 1.25, 1.25, 1.25, 1.25, 1.25)),
    ]
    for i, (factor, (label, levels)) in enumerate(FACTORS.items()):
        for j, (family, methods) in enumerate(groups.items()):
            ax = axes[i, j]
            for index, m in enumerate(["Base", *methods]):
                spec = stroke(
                    look, index, m, marker=("o", "X", "s", "P", "D", "*")[index], line=dashes[index]
                )
                ax.plot(levels, means[factor][m], label=m, mec="white", mew=0.45, **spec)
            ax.set_xticks(levels, [f"{x}%" for x in levels])
            ax.tick_params(length=2, pad=1.9, labelsize="x-small")
            ax.set_xlabel(label, fontsize="small")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.spines[["top", "right"]].set_visible(True)
            if look.spec["grid"]:
                ax.grid(True, linestyle="--", linewidth=0.5)
            if not j:
                ax.set_ylabel("AUC PR", fontsize="small")
            if not i:
                ax.set_title(family.replace(" Ensemble", "\nEnsemble"), fontsize="medium", pad=5)
                ax.legend(
                    ncol=2,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.22),
                    frameon=True,
                    fontsize="small",
                    columnspacing=0.65,
                    handlelength=1.55,
                    handletextpad=0.35,
                    borderpad=0.4,
                )
    return (
        fig,
        (
            f"{scope}；Base 在六列共用。三行分别只改变标签噪声、"
            "缺失值和额外不平衡。200% 表示原不平衡率翻倍，保留一半少数类。各小图纵轴独立。"
        ),
        {
            "datasets": None if aggregate.all() else n,
            "published_mean": bool(aggregate.all()),
            "families": groups,
            "levels": {k: v[1] for k, v in FACTORS.items()},
            "means": means,
        },
    )


def place_labels(ax: plt.Axes, points: list[tuple], look: Look) -> None:
    """Position measured text boxes without covering markers or the stratum key."""
    renderer = ax.figure.canvas.get_renderer()
    scale = look.spec["scale"]
    pixel = renderer.points_to_pixels(1.0) / min(1.0, scale)
    coords = ax.transData.transform([pt[1] for pt in points])
    radius = (look.spec["marker_size"] / 2 + 1.25) * pixel
    boxes = [[*pos - radius, *pos + radius] for pos in coords]
    key = ax.texts[0].get_window_extent(renderer).padded(4 * pixel)
    boxes.append(list(key.extents))
    xmin, ymin, xmax, ymax = ax.bbox.extents
    distances = np.linalg.norm(coords[:, None] - coords, axis=-1)
    # Fill the most crowded clusters first, with a small preference for the right.
    order = np.argsort(-(distances < 22 * pixel).sum(axis=1), kind="stable")
    for i in order:
        label, point, color = points[i]
        x, y = coords[i]
        text = ax.text(
            *point,
            label,
            ha="center",
            va="center",
            fontsize="small",
            weight="bold",
            color=color,
            zorder=5,
        )
        rect = text.get_window_extent(renderer)
        hw = (rect.width / 2 + 1.15 * pixel) / min(1.0, scale)
        hh = (rect.height / 2 + 1.1 * pixel) / min(1.0, scale)
        xx, yy = np.meshgrid(
            np.arange(xmin + hw, xmax - hw, 2 * pixel), np.arange(ymin + hh, ymax - hh, 2 * pixel)
        )
        allowed = np.ones_like(xx, dtype=bool)
        for x0, y0, x1, y1 in boxes:
            allowed &= (xx + hw < x0) | (xx - hw > x1) | (yy + hh < y0) | (yy - hh > y1)
        require(allowed.any(), "Labels too dense; shorten method names or use a larger canvas")
        cost = np.hypot(np.maximum(np.abs(xx - x) - hw, 0), np.maximum(np.abs(yy - y) - hh, 0))
        cost += 0.13 * np.hypot(xx - x, yy - y) + 0.04 * np.abs(yy - y) + 0.2 * pixel * (xx < x)
        index = np.argmin(np.where(allowed, cost, np.inf))
        cx, cy = xx.flat[index], yy.flat[index]
        boxes.append([cx - hw, cy - hh, cx + hw, cy + hh])
        dest = ax.transData.inverted().transform((cx, cy))
        text.set_position(dest)
        if (
            np.hypot(cx - x, cy - y) > max(hw, hh) + 5 * pixel
            or min(abs(cx - x), abs(cy - y)) > 6 * pixel
        ):
            ax.annotate(
                "",
                xy=point,
                xytext=dest,
                arrowprops={
                    "arrowstyle": "-",
                    "color": look.spec["muted"],
                    "lw": 0.58,
                    "shrinkA": 3,
                    "shrinkB": 2,
                },
                zorder=1,
            )
            text.set_bbox({"fc": "white", "ec": "none", "pad": 0.15, "alpha": 0.9})
