"""Error concentration and disjunct-size histograms from Weiss and Hirsh."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.integrate import trapezoid

from .data import require, validate
from .panels import integers, legend, panels
from .style import Look


def fold_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Align ten folds by the number of correct training cases in a leaf."""
    d = validate(frame, "fold rule train_correct# test_n# errors#", "fold rule")
    for key in ("train_correct", "test_n", "errors"):
        integers(d[key])
    require(d.errors.le(d.test_n).all(), "Errors exceed test support")
    require(
        d.fold.nunique() == 10 and d.groupby("fold").test_n.sum().gt(0).all(),
        "Need ten nonempty held-out folds",
    )
    d["correct"] = d.test_n - d.errors
    # A missing leaf size in a fold contributes zero cases, not a missing fold.
    grouped = d.groupby("train_correct")[["correct", "errors"]].sum().sort_index()
    return grouped / 10.0


def concentration(counts: pd.DataFrame) -> dict:
    """Calculate signed area relative to the diagonal, preserving vertical jumps."""
    cumulative = counts.cumsum()
    require((cumulative.iloc[-1] > 0).all(), "EC needs both correct cases and errors")
    x, y = (cumulative / cumulative.iloc[-1]).to_numpy().T
    xp, yp = np.r_[0.0, x], np.r_[0.0, y]
    ec = 200.0 * (trapezoid(yp, xp) - 0.5)
    checkpoints = {}
    for cutoff in (4, 16):
        stop = int(counts.index.searchsorted(cutoff, side="right"))
        checkpoints[str(cutoff)] = [float(100 * xp[stop]), float(100 * yp[stop])]
    return {
        "ec_pct": float(ec),
        "sizes": counts.index.tolist(),
        "correct_pct": (100 * x).tolist(),
        "error_pct": (100 * y).tolist(),
        "cutoffs_pct": checkpoints,
    }


def plot_ec(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare cumulative error coverage with cumulative correct-case coverage."""
    counts = fold_counts(frame)
    stats = concentration(counts)
    fig, (ax,) = panels(1, 1, (5.48, 3.45), look)
    ax.plot([0, 100], [0, 100], lw=0.72, color=look.color(1), zorder=1)
    ax.plot([0] + stats["correct_pct"], [0] + stats["error_pct"], color=look.color(0), lw=1.2)
    ax.set(
        xlabel="% Total Correct Examples Covered",
        ylabel="% Total Errors Covered",
        xlim=(0, 100),
        ylim=(0, 102),
    )
    ax.annotate("Y = X", xy=(54, 54), xytext=(65, 44), arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax.text(0.96, 0.08, f"EC = {stats['ec_pct']:.1f}%", ha="right", transform=ax.transAxes)
    # Only label actual internal cutoffs. Group coincident anchors into one note.
    anchors = {}
    for key, point in stats["cutoffs_pct"].items():
        if point not in ([0.0, 0.0], [100.0, 100.0]):
            anchors.setdefault(tuple(point), []).append(key)
    for i, ((x, y), keys) in enumerate(anchors.items()):
        label = ", ".join("0–" + k for k in keys)
        tx = min(81, x + 10) if x < 60 else max(19, x - 12)
        ty = np.clip(y + (-13 if y >= 42 else 15) + (i - 0.5) * 12, 15, 89)
        ax.annotate(
            "Disjuncts with\nSize " + label,
            xy=(x, y),
            xytext=(tx, ty),
            fontsize="small",
            ha="left" if x < 60 else "right",
            va="center",
            arrowprops={"arrowstyle": "->", "lw": 0.7},
        )
    return (
        fig,
        (
            "按叶子正确覆盖的训练样本数从少到多累计，横轴和纵轴分别以正确和错误的测试样本总数为分母。"
            "EC 为曲线相对对角线的有符号面积占半个单位正方形的百分比；正值表示错误偏向小析取项。"
        ),
        stats,
    )


def plot_rule_bins(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot fold-averaged correct cases and errors in ten-size intervals."""
    d = fold_counts(frame)
    # Do not materialize the unobserved bins of a large tree.
    bins = d.groupby((d.index // 10) * 10).sum()
    left = bins.index.to_numpy(dtype=int)
    fig, (ax,) = panels(1, 1, (5.02, 3.33), look)
    centers = left + 5
    ax.bar(
        centers,
        bins.correct,
        width=6,
        fc=look.color(1),
        ec=look.color(0),
        lw=0.8,
        label="Number Correct",
    )
    ax.bar(
        centers,
        bins.errors,
        width=6,
        bottom=bins.correct,
        fc=look.color(0),
        ec=look.color(0),
        lw=0.8,
        label="Number Errors",
    )
    stop = int(left.max() + 10)
    stride = max(1, int(np.ceil(stop / 130)))
    ax.set(
        xlim=(0, stop),
        xticks=np.arange(10, stop + 1, 10 * stride),
        xlabel="Disjunct Size",
        ylabel="Number of Examples",
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    handles, labels = ax.get_legend_handles_labels()
    legend(ax, handles=handles[::-1], labels=labels[::-1], loc="best")
    return (
        fig,
        (
            "按各叶子正确覆盖的训练样本数分箱，区间为 0 至 9、10 至 19，依此类推。"
            "每根柱的下、上两段分别为十个留出折的平均正确数与平均错误数；没有该区间的折按零计。"
        ),
        {
            "folds": 10,
            "bin_left": left.tolist(),
            "mean_correct": bins.correct.tolist(),
            "mean_errors": bins.errors.tolist(),
        },
    )
