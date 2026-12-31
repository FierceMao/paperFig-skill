"""Conditional single-classifier and paired cost intervals, not ROC bands."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from .cost_envelopes import COST_AXIS, COST_LABEL, counts, frame_cost
from .data import require, validate
from .panels import integers, panels
from .style import Look

SEED = 173
PAIR_DRAWS = 2000
GRID = np.linspace(0, 1, 201)


def _limits(lines: np.ndarray) -> dict:
    """Return fifth-from-either-end order statistics per hundred draws."""
    rank = len(lines) // 20
    values = lines[:, 0, None] * (1 - GRID) + lines[:, 1, None] * GRID
    values.partition((rank - 1, len(lines) - rank), axis=0)
    return {
        "pc": GRID.tolist(),
        "lower": values[rank - 1].tolist(),
        "upper": values[-rank].tolist(),
        "rank_per_tail": rank,
        "level_pointwise": 0.90,
    }


def binomial_summary(frame: pd.DataFrame) -> dict:
    """Resample the two truth rows independently with fixed class totals."""
    d = counts(frame, "draws#")
    require(len(d) == 1, "Provide exactly one confusion matrix")
    integers(d.draws, 100)
    n = int(d.draws.iloc[0])
    require(
        n == 100 or 500 <= n <= 20000 and n % 20 == 0,
        "Use 100 for the paper illustration or a multiple of 20 in [500,20000]",
    )
    r = d.iloc[0]
    pos, neg = int(r.tp + r.fn), int(r.fp + r.tn)
    fpr, fnr = float(r.fp / neg), float(r.fn / pos)
    rng = np.random.default_rng(SEED)
    fp = rng.binomial(neg, fpr, n)
    fn = rng.binomial(pos, fnr, n)
    lines = np.column_stack((fp / neg, fn / pos))
    unique, freq = np.unique(lines, axis=0, return_counts=True)
    return {
        "matrix": [[int(r.tp), int(r.fn)], [int(r.fp), int(r.tn)]],
        "test_positive_fraction": pos / (pos + neg),
        "rates": [fpr, fnr],
        "seed": SEED,
        "draws": n,
        "resampled_endpoints": unique.tolist(),
        "multiplicity": freq.tolist(),
        **_limits(lines),
    }


def _draw_matrix(ax: plt.Axes, stats: dict, look: Look) -> None:
    """Show the directions of conditioning next to the cost graph."""
    ax.set_axis_off()
    ax.set_box_aspect(1)
    ax.set(xlim=(-1.22, 3.11), ylim=(-0.8, 3.23))
    ink = look.color(0)

    def label(x: float, y: float, value: str, size: float = 10) -> None:
        ax.text(x, y, value, ha="center", va="center", fontsize=size, color=ink)

    for x in (0, 1, 2):
        ax.plot([x, x], [-0.63, 3.0], color=ink, ls=(0, (5, 4)), lw=0.60)
        ax.plot([-1.06, 2.83], [x, x], color=ink, ls=(0, (5, 4)), lw=0.60)
    ax.plot([-1.05, 0], [3.0, 2], color=ink, lw=0.6, ls=(0, (5, 4)))
    ax.add_patch(Rectangle((0, 0), 2, 2, fill=False, linewidth=1.1, edgecolor=ink))
    label(-0.38, 2.86, "Pred.", 9)
    label(-0.84, 2.27, "Act.", 9)
    for k, (a, b) in enumerate(stats["matrix"]):
        name = ("Pos\n(+)", "Neg\n(−)")[k]
        label(k + 0.5, 2.49, name)
        label(-0.53, 1.5 - k, name)
        label(0.5, 1.62 - k, str(a))
        label(1.5, 1.62 - k, str(b))
        sub = ("₁", "₂")[k]
        label(0.5, 1.24 - k, "P" + sub, 9)
        label(1.5, 1.24 - k, "1−P" + sub, 9)
        label(2.48, 1.5 - k, str(a + b))
    label(2.48, -0.39, str(sum(map(sum, stats["matrix"]))))


def plot_cost_interval(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Rebuild the paired panels of Figure 16 from a single confusion matrix."""
    stats = binomial_summary(frame)
    fig, (matrix, ax) = panels(2, 2, (3.32, 3.23), look)
    _draw_matrix(matrix, stats, look)
    frame_cost(ax, 1)
    ax.set(xlabel=COST_LABEL, ylabel=COST_AXIS, yticks=np.linspace(0, 1, 11))
    # Repeated endpoint pairs lie on identical lines. Preserve their weights in the audit.
    ax.plot([0, 1], np.array(stats["resampled_endpoints"]).T, color=look.color(1), lw=0.42)
    ax.axvline(stats["test_positive_fraction"], color=look.color(0), lw=0.73)
    ax.plot([0, 1], stats["rates"], color=look.color(0), lw=look.spec["line_width"])
    for bound in ("lower", "upper"):
        ax.plot(
            stats["pc"],
            stats[bound],
            color=look.color(0),
            lw=look.spec["line_width"] * 0.86,
            ls=(0, (2, 1.5)),
        )
    return (
        fig,
        (
            "左为混淆矩阵，行是真类、列为预测，P1 和 P2 分别为真阳性率和假阳性率。"
            f"右图按真实类别分别二项重抽 {stats['draws']} 次，保持两行总数不变。"
            "细线为抽样代价线，重合项只描一次。粗实线为观测代价，虚线为逐点 90% 区间，"
            "竖线标注等代价时测试集的正类占比，不是最优阈值。"
            + ("此处仅按论文示意抽取 100 次，不作精确推断。" if stats["draws"] == 100 else "")
        ),
        stats,
    )


def _joint_errors(data: pd.DataFrame, truth: int) -> np.ndarray:
    """Count joint errors in the order neither, second only, first only, both."""
    part = data[data.truth == truth]
    require(len(part) > 0, "Both true classes are required")
    code = 2 * (part["first"] != truth).to_numpy(int) + (part["second"] != truth).to_numpy(int)
    return np.bincount(code, minlength=4)


def paired_summary(frame: pd.DataFrame) -> dict:
    """Stratified multinomial draws preserve correlation within each true class."""
    d = validate(frame, "scenario id truth# first# second#", "scenario id")
    require(len(d.scenario.unique()) in (1, 2), "Provide one or two paired scenarios")
    require(
        d[["truth", "first", "second"]].isin([0, 1]).all().all(),
        "Supply hard binary test predictions, not scores",
    )
    stats = {}
    reference = None
    for scenario, block in d.groupby("scenario", sort=False):
        identity = block.set_index("id").truth.sort_index()
        if reference is not None:
            require(identity.equals(reference), "Match sample IDs and truth across scenarios")
        reference = identity
        # The same seed gives identical results if two panels have identical tables.
        rng = np.random.default_rng(SEED)
        draws = []
        endpoints = []
        joints = []
        for truth in (0, 1):
            joint = _joint_errors(block, truth)
            joints.append(joint.tolist())
            n = int(joint.sum())
            errors = (joint[[2, 1]] + joint[3]) / n
            endpoints.append(errors)
            simulated = rng.multinomial(n, joint / n, size=PAIR_DRAWS)
            draws.append((simulated[:, 2] - simulated[:, 1]) / n)
        a, b = np.asarray(endpoints).T
        stats[scenario] = {
            "n": len(block),
            "joint_errors": joints,
            "first": a.tolist(),
            "second": b.tolist(),
            "difference": (a - b).tolist(),
            **_limits(np.column_stack(draws)),
        }
    return {
        "draws": PAIR_DRAWS,
        "seed": SEED,
        "contrast": "first - second",
        "joint_order": ["neither", "second_only", "first_only", "both"],
        "panels": stats,
    }


def plot_cost_difference(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show cost differences per paired test set without independent resampling."""
    stats = paired_summary(frame)
    blocks = stats["panels"]
    fig, axes = panels(len(blocks), 2, (3.56, 3.36), look)
    high = max(max(*r["first"], *r["second"], *r["upper"]) for r in blocks.values())
    low = min(min(r["lower"]) for r in blocks.values())
    ymax = 1 if high > 0.5 else 0.5
    ymin = -1 if low < -0.5 else -0.5
    for ax, report in zip(axes, blocks.values()):
        frame_cost(ax, ymax, ymin)
        if ymax - ymin == 1:
            ax.set_yticks(np.linspace(-0.5, 0.5, 11))
        ax.set(xlabel=COST_LABEL, ylabel=COST_AXIS)
        ax.fill_between(
            report["pc"],
            report["lower"],
            report["upper"],
            color=look.color(1),
            lw=0,
            alpha=1 if look.source_colors(kind) else 0.34,
        )
        ax.axhline(0, lw=0.65, color=look.color(0))
        for i, name in enumerate(("first", "second")):
            ax.plot(
                [0, 1],
                report[name],
                ls=(0, (2, 1.6)),
                color=look.color(i * 2),
                lw=look.spec["line_width"] * 0.89,
            )
        ax.plot([0, 1], report["difference"], lw=look.spec["line_width"], color=look.color(0))
    desc = "、".join(f"{name}（{r['n']} 个样本）" for name, r in blocks.items())
    return (
        fig,
        (
            f"面板依次为{desc}。虚线为两个分类器的归一化代价，实线为 first 减 second，负值表示 first 代价较低。"
            "在真实正负类内分别对两者的联合预测作 2000 次多项重抽。阴影为差值的逐点 90% 区间，"
            "不等于同时置信带，也不涵盖重复训练或重新选择阈值的波动。"
        ),
        stats,
    )
