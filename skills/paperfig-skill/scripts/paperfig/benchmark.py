"""KCUE and CLIMB panels with paired observations and resource measurements."""

from __future__ import annotations

import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .layout import log_ticks
from .data import grid, paired_scores, require, unit, validate
from .panels import complete, constant, legend, ordered, panels, stroke
from .style import Look, cell_text


def plot_pairwise(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show control vs competitor G-mean on the same datasets."""
    scores = paired_scores(frame)
    require(ref in scores, "Choose a valid --reference for the vertical axis")
    others = scores.drop(columns=ref)
    fig, axes = panels(len(others.columns), 4, (2.12, 2.28), look, True)
    info = {}
    for ax, (other, values) in zip(axes, others.items()):
        delta = (scores[ref] - values).to_numpy()
        wins, ties, losses = [int(m.sum()) for m in (delta > 0, delta == 0, delta < 0)]
        info[other] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_difference": float(delta.mean()),
        }
        ax.plot([0, 1], [0, 1], ls="--", color=look.spec["muted"], lw=0.74)
        for i, mask in enumerate((delta > 0, delta < 0, delta == 0)):
            ax.scatter(
                values[mask],
                scores[ref][mask],
                c=look.color(i),
                edgecolor=look.spec["ink"],
                linewidths=0.3,
                alpha=0.8,
                s=look.spec["marker_size"] ** 2 * 0.73,
                marker=("^", "v", "o")[i] if look.spec["palette"] == "mono" else "o",
            )
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 6))
        ax.set_box_aspect(1)
        ax.tick_params(length=2, pad=1, labelsize="small")
        ax.set_title(f"{ref} vs {other}", fontsize="small", pad=3)
        ax.text(
            0.04,
            0.947,
            f"W/T/L {wins}/{ties}/{losses}\nD {delta.mean():+.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize="x-small",
            bbox=dict(fc="white", ec="#bfbfbf", pad=1.1, lw=0.48, alpha=0.82),
        )
    fig.supxlabel("Comparison algorithm G-M", fontsize="medium")
    fig.supylabel(f"{ref} G-M", fontsize="medium")
    return (
        fig,
        (
            f"每点为一个配对数据集的 G-mean，上方表示 {ref} 更高。W/T/L 为胜、平、负数据集数；"
            "D 采用纵坐标减横坐标的等权平均差。"
        ),
        info,
    )


def plot_cost(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep independently measured resource averages separate from scores."""
    data = validate(frame, "dataset method gmean# f1# mcc# cost# resource")
    complete(data, "dataset method")
    unit(data.gmean)
    unit(data.f1)
    require(data.mcc.between(-1, 1).all(), "MCC must be in [-1,1]")
    require(
        (data.cost > 0).all() and data.resource.nunique() == 1, "Use one positive resource type"
    )
    resource = data.resource.iloc[0]
    require(resource in ("time_s", "memory_mb"), "Expected time_s or memory_mb")
    constant(data, "method", "cost")
    methods = ordered(data, "method")
    result = data.groupby("method", sort=False)[["gmean", "f1", "mcc", "cost"]].mean()
    fig, axes = panels(3, 3, (3.1, 3.09), look, True)
    title = (
        "Average time cost (s, log scale)"
        if resource == "time_s"
        else "Average memory cost (MB, log scale)"
    )
    for ax, (key, label) in zip(axes, [("gmean", "G-M"), ("f1", "F-M"), ("mcc", "Mcc")]):
        ax.set(xscale="log", xlabel=title, ylabel=label)
        log_ticks(ax.xaxis, dense=data.cost.max() / data.cost.min() < 8)
        for i, m in enumerate(methods):
            sty = stroke(look, i, m, marker=("*", "^", "o", "s", "D", "v", "*")[i % 7])
            ax.plot(
                result.at[m, "cost"],
                result.at[m, key],
                label=m,
                **sty,
                mfc=sty["color"] if i in (0, len(methods) - 1) else "white",
            )
        ax.margins(x=0.065, y=0.075)
        legend(ax, loc="lower right", fontsize="x-small", ncol=math.ceil(len(methods) / 8))
    return (
        fig,
        "各方法跨数据集的等权平均 G-mean、F-measure 和 MCC 对独立成本实验的平均资源消耗，横轴采用对数刻度。",
        {
            "resource": resource,
            "datasets": data.dataset.nunique(),
            "methods": result.to_dict(orient="index"),
        },
    )


def strict_wins(table: pd.DataFrame) -> np.ndarray:
    """Return P(row > column), with ties in the denominator but not the numerator."""
    a = table.to_numpy(float)
    return np.stack([(a[:, i, None] > a).mean(axis=0) for i in range(a.shape[1])])


def plot_win_matrix(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot grouped strict AUPRC win fractions with an empty diagonal."""
    data = validate(frame, "dataset method family auprc#", "dataset method")
    unit(data.auprc)
    constant(data, "method", "family")
    table = grid(data, "dataset", "method", "auprc")
    families = data.drop_duplicates("method").groupby("family", sort=False).method.agg(list)
    methods = sum(families.tolist(), [])
    k = len(methods)
    require(2 <= k <= 45 and len(table) >= 2, "Use 2–45 methods and >=2 paired datasets")
    win = strict_wins(table[methods])
    diag = np.eye(k, dtype=bool)
    side = max(5.45, 0.325 * k + 1.0)
    fig, ax = plt.subplots(figsize=(side + 0.65, side), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("wins", [look.color(1), "#e4e4e4", look.color(0)])
    if look.source_colors(kind):
        cmap = plt.get_cmap("coolwarm_r")
    elif look.spec["palette"] == "mono":
        cmap = plt.get_cmap("Greys")
    image = ax.imshow(
        np.ma.array(win, mask=diag), cmap=cmap, vmin=0, vmax=1, interpolation="nearest"
    )
    ax.set_xticks(range(k), methods, rotation=90, fontsize="small")
    ax.set_yticks(range(k), methods, fontsize="small")
    ax.tick_params(length=2, pad=2)
    ax.spines[["top", "right"]].set_visible(True)
    for i, j in zip(*np.where(~diag)):
        v = win[i, j]
        ax.text(
            j,
            i,
            f"{100 * v:.0f}%",
            ha="center",
            va="center",
            color=cell_text(cmap(v)),
            fontsize=look.spec["font_size"] * (0.74 if k > 10 else 0.95),
        )
    left = 0
    for label, items in families.items():
        center = (left + len(items) / 2) / k
        if left:
            ax.axhline(left - 0.5, color=look.spec["ink"], lw=0.86)
            ax.axvline(left - 0.5, color=look.spec["ink"], lw=0.86)
        title = textwrap.fill(label, max(5, int(5.3 * len(items))), break_long_words=False)
        ax.text(
            center, 1.015, title, transform=ax.transAxes, ha="center", va="bottom", fontsize="small"
        )
        ax.text(
            1.015,
            1 - center,
            title,
            transform=ax.transAxes,
            ha="left",
            va="center",
            rotation=90,
            fontsize="small",
        )
        left += len(items)
    fig.colorbar(image, ax=ax, shrink=0.87, pad=0.11, aspect=28)
    return (
        fig,
        (
            "每格为行方法的 AUPRC 严格高于列方法的数据集占比；平局计入分母，不给任何一方胜场。"
            "对角线留空，标注为四舍五入百分比。"
        ),
        {
            "datasets": len(table),
            "methods": methods,
            "family": families.to_dict(),
            "strict_win_fraction": [
                [None if i == j else float(v) for j, v in enumerate(row)]
                for i, row in enumerate(win)
            ],
        },
    )


def plot_runtime(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Faceted average training cost and AUPRC by the four CLIMB IR strata."""
    d = validate(frame, "dataset ir# method family seconds# auprc#")
    complete(d, "dataset method")
    unit(d.auprc)
    require(
        (d.ir > 2).all() and (d.seconds >= 0).all(), "CLIMB requires IR > 2 and nonnegative time"
    )
    constant(d, "dataset", "ir")
    constant(d, "method", "family")
    require(ref in set(d.method), "Set --reference to the unmodified baseline")
    names = [
        "Low imbalance\nIR < 5",
        "Medium imbalance\n5 ≤ IR < 10",
        "High imbalance\n10 ≤ IR < 50",
        "Extreme imbalance\nIR ≥ 50",
    ]
    d["stratum"] = np.searchsorted([5.0, 10.0, 50.0], d.ir.to_numpy(), side="right")
    require(d.stratum.nunique() == 4, "Missing IR stratum (5, 10, 50)")
    families = ordered(d[d.method != ref], "family")
    require(1 <= len(families) <= 8, "Need 1–8 non-baseline families")
    markers = ("D", "v", "+", "s", "x", "^", "o", "P")
    fig, axes = panels(4, 2, (4.73, 2.88), look, True)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=0.082, bottom=0.092, top=0.90, right=0.97, hspace=0.24, wspace=0.18)
    stats = {}
    for group, ax in enumerate(axes):
        block = d[d.stratum == group]
        means = block.groupby("method", sort=False).agg(
            {"seconds": "mean", "auprc": "mean", "family": "first"}
        )
        n = block.dataset.nunique()
        stats[str(group)] = {"datasets": n, "means": means.to_dict(orient="index")}
        ax.axhline(means.at[ref, "auprc"], color="#767676", lw=0.9, ls="--")
        ax.axvline(means.at[ref, "seconds"], color="#767676", lw=0.8, ls="--")
        ax.margins(x=0.13, y=0.15)
        for name, row in means.iterrows():
            base = name == ref
            index = 0 if base else families.index(row.family)
            color = look.spec["muted"] if base else look.color(index)
            ax.plot(row.seconds, row.auprc, marker="o" if base else markers[index], color=color)
        ax.set_ylabel("Avg. AUPRC")
        if group >= 2:
            ax.set_xlabel("Avg. Training Time (s)")
        ax.text(
            0.965,
            0.063,
            f"{names[group]} ({n} datasets)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            bbox=dict(fc="white", ec="#929292", boxstyle="round,pad=.24", lw=0.65, alpha=0.92),
            fontsize="small",
        )
    fig.canvas.draw()
    # Use measured label boxes so close baselines remain distinguishable.
    renderer = fig.canvas.get_renderer()
    for group, ax in enumerate(axes):
        occupied = [ax.texts[0].get_window_extent(renderer)]
        for name, row in stats[str(group)]["means"].items():
            color = look.spec["muted"] if name == ref else look.color(families.index(row["family"]))
            ann = ax.annotate(
                name,
                (row["seconds"], row["auprc"]),
                xytext=(3, 3),
                textcoords="offset points",
                color=color,
                fontsize="small",
                weight="bold",
                va="center",
            )
            for dx, dy in [
                (4, 4),
                (4, -6),
                (-4, 5),
                (-4, -6),
                (4, 13),
                (-4, -14),
                (4, -16),
                (-4, 16),
                (5, 21),
            ]:
                ann.set_ha("left" if dx > 0 else "right")
                ann.set_position((dx, dy))
                box = ann.get_window_extent(renderer).expanded(1.04, 1.07)
                if (
                    ax.bbox.contains(*box.min)
                    and ax.bbox.contains(*box.max)
                    and not any(box.overlaps(b) for b in occupied)
                ):
                    break
            occupied.append(box)
    handles = [
        Line2D([], [], ls="", marker=markers[i], color=look.color(i), label=label)
        for i, label in enumerate(families)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=min(len(families), 6),
        frameon=True,
        columnspacing=0.85,
        handletextpad=0.25,
        fontsize="small",
    )
    return (
        fig,
        (
            f"按原始不平衡率划分数据集，各点表示组内等权平均训练时间和 AUPRC。"
            f"水平与竖直虚线分别标记 {ref} 的组内平均 AUPRC 与耗时；各面板坐标范围不同。"
        ),
        stats,
    )
