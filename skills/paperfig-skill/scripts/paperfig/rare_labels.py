"""Separate vocabulary frequency from training-defined few-shot label recall."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from .data import require, validate
from .layout import log_ticks
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look


def plot_inventory(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep absent vocabulary entries visible without ever taking log(0)."""
    d = validate(frame, "label count#", "label")
    integers(d["count"])
    ordered_counts = d.sort_values(["count", "label"], ascending=[False, True])["count"].to_numpy()
    n = len(d)
    seen = int(np.sum(ordered_counts > 0))
    common = int(np.sum(ordered_counts > 10))
    require(seen > 0, "At least one observed label is required")
    fig, (ax,) = panels(1, 1, (5.68, 3.24), look)
    ax.set_yscale("log")
    log_ticks(ax.yaxis)
    ax.step(
        np.arange(1, seen + 1),
        ordered_counts[:seen],
        where="mid",
        lw=2.1,
        color=look.color(0),
        marker="o" if seen == 1 else "",
    )
    for point in sorted({common, seen, n} - {0}):
        ax.axvline(point, ls=(0, (3, 3)), lw=1, color=look.color(1))
    # Narrow spans cannot contain a count label; keep the annotation outside instead.
    zones = [
        (common, seen, f"{seen - common:,} labels\n1 to 10 times"),
        (seen, n, f"{(n - seen) / n:.1%} of labels\nnever observed"),
    ]
    if min(seen - common, n - seen) >= n * 0.23 and ordered_counts[0] > 100:
        for lo, hi, label in zones:
            ax.text(
                (lo + hi) / 2,
                0.76,
                label,
                ha="center",
                va="center",
                fontsize="small",
                transform=ax.get_xaxis_transform(),
            )
    else:
        ax.text(
            0.5,
            1.025,
            "    ".join(label.replace("\n", ": ") for _, _, label in zones),
            ha="center",
            va="bottom",
            fontsize="small",
            transform=ax.transAxes,
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelrotation=45)
    ax.tick_params(axis="both", which="both", length=0)
    ax.set(
        xlim=(0, n * 1.003),
        ylim=(0.62, max(12, ordered_counts[0] * 1.65)),
        ylabel="Label Frequency",
        xlabel="Sorted Label ID",
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    stats = {
        "inventory": n,
        "observed": seen,
        "count_over_10": common,
        "count_1_to_10": seen - common,
        "absent": n - seen,
        "absent_fraction": (n - seen) / n,
    }
    return (
        fig,
        (
            f"将完整标签词表中的 {n} 个标签按指定语料中的出现次数降序排列。"
            f"{seen - common} 个出现 1 至 10 次，{n - seen} 个从未出现。纵轴为对数，零频标签仅保留横轴位置。"
            "频数界线描述语料分布，不是少样本评估的训练标签阈值。"
        ),
        stats,
    )


def fewshot_recall(frame: pd.DataFrame) -> dict:
    """Restrict candidates before ranking, then average recalls over eligible documents."""
    d = validate(frame, "doc method label train_n# truth# score#")
    integers(d.train_n)
    require(d.truth.isin([0, 1]).all(), "Use binary relevance")
    constant(d, "label", "train_n")
    names = ordered(d, "method")
    require(2 <= len(names) <= 8, "Compare 2–8 methods")
    rare = d[d.train_n.between(1, 5)]
    require(rare.label.nunique() >= 100, "Provide at least 100 labels observed 1–5 times")
    require(
        set(rare.method) == set(names) and rare.doc.nunique() == d.doc.nunique(),
        "All documents and methods need candidate scores",
    )
    complete(rare, "doc method label")
    constant(rare, "doc label", "truth")
    stats = {
        "candidates": int(rare.label.nunique()),
        "documents": int(rare.doc.nunique()),
        "recall": {},
        "k": list(range(1, 101)),
    }
    for name in names:
        block = rare[rare.method == name].sort_values(
            ["doc", "score", "label"], ascending=[True, False, True]
        )
        truth = block.truth.to_numpy(dtype=float).reshape(-1, stats["candidates"])
        support = truth.sum(axis=1)
        use = support > 0
        require(use.any(), "No document has a true few-shot label")
        hits = truth[use, :100].cumsum(axis=1)
        stats["recall"][name] = (hits / support[use, None]).mean(axis=0).tolist()
        stats["eligible"] = int(use.sum())
        stats["excluded"] = int((~use).sum())
    return stats


def plot_fewshot(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Reconstruct the group-relative R@k curve, not a vocabulary-wide ranking."""
    stats = fewshot_recall(frame)
    fig, (ax,) = panels(1, 1, (4.72, 3.22), look)
    lines = ["--", "-", (0, (2, 1, 7, 1)), (0, (4, 1, 1, 1, 1, 1)), (0, (8, 1)), ":", "--", "-."]
    for i, (method, y) in enumerate(stats["recall"].items()):
        ax.plot(
            stats["k"],
            y,
            label=method,
            lw=1.94,
            **stroke(look, i, method, marker="", line=lines[i]),
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(
        xlim=(-3, 104),
        ylim=(-0.015, None),
        xlabel="k",
        ylabel="Recall at k",
        xticks=range(0, 101, 20),
    )
    legend(ax, ncols=2, fontsize="small", frameon=False, loc="best")
    return (
        fig,
        (
            f"在 {stats['candidates']} 个训练频次为 1 至 5 的标签内重新排序。对含有该组真标签的 "
            f"{stats['eligible']} 篇文档分别计算前 k 个候选的召回率，再按文档等权平均。"
            f"排除 {stats['excluded']} 篇无该组真标签的文档。该曲线不是完整标签词表的检索召回。"
        ),
        stats,
    )
