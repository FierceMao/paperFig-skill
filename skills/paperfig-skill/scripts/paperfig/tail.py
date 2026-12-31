"""Per-class and grouped performance for long-tailed datasets."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import grid, require, validate
from .layout import legend, log_ticks
from .style import Look, lighten


def plot_tail(frame: pd.DataFrame, kind: str, _: str, look: Look) -> tuple:
    """Order by training frequency or compare predeclared shot groups."""
    d = validate(frame, "method group train_n# test_n# correct#", "method group")
    for key in ("train_n", "test_n", "correct"):
        require((d[key] % 1 == 0).all(), "Use integer counts")
    require(
        ((d.train_n > 0) & (d.test_n > 0) & (d.correct >= 0) & (d.correct <= d.test_n)).all(),
        "Invalid class counts",
    )
    for col in ("train_n", "test_n"):
        require(
            (grid(d, "group", "method", col).nunique(axis=1) == 1).all(),
            "Counts must agree across methods",
        )
    t = grid(d.assign(recall=d.correct / d.test_n), "group", "method", "recall")
    require(t.shape[1] <= 8, "Choose at most eight methods")
    counts = d.drop_duplicates("group").set_index("group").train_n
    if kind == "tail":
        counts = counts.sort_values(ascending=False, kind="stable")
        t = t.loc[counts.index]
        fig, (top, ax) = plt.subplots(
            2, 1, figsize=(5.45, 3.2), sharex=True, height_ratios=[1, 2], layout="constrained"
        )
        top.bar(np.arange(len(t)), counts, color=lighten(look.colors[0], 0.35), width=0.86)
        top.set_ylabel("Train n")
        top.set_yscale("log")
        log_ticks(top.yaxis)
        top.set_ylim(bottom=max(0.5, counts.min() / 2))
    else:
        fig, ax = plt.subplots(figsize=(4.35, 2.95), layout="constrained")
    x = np.arange(len(t))
    strokes = look.series(t.columns)
    for j, col in enumerate(t):
        if kind == "tail":
            ax.plot(x, t[col], **strokes[col], label=col)
        else:
            ax.scatter(
                x + (j - (len(t.columns) - 1) / 2) * 0.65 / t.shape[1],
                t[col],
                marker=strokes[col]["marker"],
                color=strokes[col]["color"],
                label=col,
                s=27,
            )
    step = max(1, math.ceil(len(t) / 14))
    ax.set_xticks(x[::step], t.index[::step], rotation=35 if len(t) > 6 else 0)
    ax.set_ylim(-0.025, 1.025)
    ax.set_ylabel("Class recall" if kind == "tail" else "Group recall (micro)")
    ax.set_xlabel(
        "Class by decreasing training frequency" if kind == "tail" else "Training frequency group"
    )
    ax.grid(look.spec["grid"], axis="y")
    legend(fig, look, *ax.get_legend_handles_labels(), ncols=4)
    note = (
        "上图为训练集中各类样本数（对数轴），下图为同序的逐类召回率。"
        if kind == "tail"
        else "各组按训练频次预先定义，显示组内正确数除以该组测试总数，按样本加权。"
    )
    return fig, note, t.to_dict()
