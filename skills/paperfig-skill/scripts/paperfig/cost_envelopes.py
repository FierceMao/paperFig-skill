"""Drummond and Holte: ROC duality and operating ranges of sampled classifiers."""

from __future__ import annotations

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, validate
from .panels import integers, panels, stroke
from .style import Look

RATIOS = (10, 5, 2, 1)
COUNTS = "tp# fn# fp# tn#"
PRIOR_LABEL = "P(+) – Probability of Positive"
COST_LABEL = "PC(+) – Probability Cost"
COST_AXIS = "Normalized Expected Cost"


def counts(frame: pd.DataFrame, fields: str = "", keys: str = "") -> pd.DataFrame:
    """Validate fixed-decision counts and a common pair of true-class totals."""
    d = validate(frame, fields + " " + COUNTS, keys)
    for col in ("tp", "fn", "fp", "tn"):
        integers(d[col])
        require(d[col].le(2**52 - 1).all(), "Counts exceed exact numeric range")
        d[col] = d[col].astype("int64")
    for total in (d.tp + d.fn, d.fp + d.tn):
        require(total.nunique() == 1 and total.iloc[0] > 0, "Match both nonzero true-class totals")
    return d


def _rates(d: pd.DataFrame) -> list[tuple[Fraction, Fraction]]:
    """Get (FPR, FNR) as exact fractions, including exact zeros and ties."""
    return [
        (Fraction(r.fp, r.fp + r.tn), Fraction(r.fn, r.tp + r.fn))
        for r in d.itertuples(index=False)
    ]


def _lower(lines: list[tuple[Fraction, Fraction]]) -> dict:
    """Find active lines in slope order without rounding intersections to a grid."""
    # Every pair holds the two endpoints, not a slope and intercept.
    zero, one = Fraction(0), Fraction(1)
    stack: list[tuple[Fraction, Fraction, Fraction]] = []
    for fp, fn in sorted(set(lines), key=lambda p: (p[0] - p[1], p[0])):
        slope = fn - fp
        if stack and slope == stack[-1][1]:
            continue  # Equal slope, larger intercept.
        start = zero
        while stack:
            left, prev_slope, prev_fp = stack[-1]
            start = (fp - prev_fp) / (prev_slope - slope)
            if start > left:
                break
            stack.pop()
        if not stack:
            start = zero
        if start < one:
            stack.append((start, slope, fp))
    knots = [float(x) for x, _, _ in stack] + [1.0]
    costs = [float(fp + k * x) for x, k, fp in stack] + [float(stack[-1][1] + stack[-1][2])]
    return {
        "x": knots,
        "cost": costs,
        "active": [[float(fp), float(fp + k)] for _, k, fp in stack],
    }


def _operating_range(lines: list[tuple[Fraction, Fraction]]) -> list[float]:
    """Return the strict interval beating both constant decisions, or no interval."""
    # Any useful segment is strictly below both baselines at one half.
    valid = [(fp, fn) for fp, fn in lines if fp + fn < 1]
    if not valid:
        return []
    left = min(fp / (1 + fp - fn) for fp, fn in valid)
    right = max((1 - fp) / (1 + fn - fp) for fp, fn in valid)
    return [float(left), float(right)]


def hull_summary(frame: pd.DataFrame) -> dict:
    """Include the two constant classifiers in both spaces of Figure 4."""
    d = counts(frame, "candidate", "candidate")
    require(len(d) >= 2, "Need two or more candidate decisions")
    rates = _rates(d)
    constants = [(Fraction(0), Fraction(1)), (Fraction(1), Fraction(0))]
    lines = sorted(set(rates + constants))
    envelope = _lower(lines)
    corners = [[fp, 1 - fn] for fp, fn in envelope["active"]]
    if corners[0] != [0.0, 0.0]:
        corners.insert(0, [0.0, 0.0])
    if corners[-1] != [1.0, 1.0]:
        corners.append([1.0, 1.0])
    return {
        "rates": {k: [float(fp), float(fn)] for k, (fp, fn) in zip(d.candidate, rates)},
        "lines": [[float(fp), float(fn)] for fp, fn in lines],
        "envelope": envelope,
        "hull": corners,
        "operating_range_open": _operating_range(rates),
        "added_constants": len(lines) - len(set(rates)),
    }


def sampling_summary(frame: pd.DataFrame) -> dict:
    """Keep training ratios, deployment prior and FP:FN cost ratios separate."""
    d = counts(frame, "sampling ratio# prior#", "sampling ratio")
    require(set(d.sampling) == {"over", "under"}, "Supply over and under experiments")
    require(d.ratio.gt(0).all(), "Training ratios must be positive")
    p = float(d.prior.iloc[0])
    require(d.prior.nunique() == 1 and 0 < p < 1, "One deployment prior in (0,1) required")
    marks = [p / (p + (1 - p) * ratio) for ratio in RATIOS]
    require(min(np.diff(marks)) > 0, "Cost annotations coincide at this numeric precision")
    result = {"prior": p, "fp_to_fn": list(RATIOS), "pc": marks, "panels": {}}
    for name in ("over", "under"):
        sub = d[d.sampling == name].sort_values("ratio")
        require(len(sub) >= 2, "At least two training ratios per panel")
        rates = _rates(sub)
        interval = _operating_range(rates)
        result["panels"][name] = {
            "training_ratios": sub.ratio.tolist(),
            "lines": [[float(fp), float(fn)] for fp, fn in rates],
            "envelope": _lower(rates),
            "operating_range_open": interval,
            "beats_constants": [bool(interval and interval[0] < x < interval[1]) for x in marks],
        }
    return result


def frame_cost(ax: plt.Axes, ymax: float, ymin: float = 0, step: float = 0.1) -> None:
    """Use inward ticks and square axes; retain the paper's distinct y scales."""
    ax.set(xlim=(0, 1), ylim=(ymin, ymax))
    ax.set_box_aspect(1)
    ax.set_xticks(np.arange(0, 1 + step / 2, step))
    ax.tick_params(direction="in", top=True, right=True, labelsize=7, pad=2, length=2.5)


def _draw_lines(ax: plt.Axes, report: dict, look: Look, use_marks: bool) -> None:
    """Draw every candidate before highlighting the pointwise lower envelope."""
    for line in report["lines"]:
        ax.plot([0, 1], line, lw=0.45, color=look.color(1), zorder=1)
    env = report["envelope"]
    style = stroke(look, 0, "envelope", marker="s" if use_marks else "")
    ax.plot(
        env["x"],
        env["cost"],
        **style,
        lw=look.spec["line_width"] * 1.32,
        ms=2.6,
        mfc="white",
        mew=0.6,
        zorder=3,
    )


def plot_roc_envelope(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show the duality of the upper ROC hull and minimum error by deployment prior."""
    stats = hull_summary(frame)
    fig, (roc, cost) = panels(2, 2, (3.42, 3.35), look)
    points = np.array(stats["lines"])
    hull = np.array(stats["hull"])
    frame_cost(roc, 1, step=0.5)
    roc.set(xlabel="False Positive Rate", ylabel="True Positive Rate", yticks=[0, 0.5, 1])
    roc.plot(*hull.T, color=look.color(0), lw=look.spec["line_width"])
    roc.plot(
        points[:, 0],
        1 - points[:, 1],
        ls="none",
        color=look.color(0),
        marker="s",
        ms=3,
        mew=0.72,
        mfc="none",
        clip_on=False,
    )
    frame_cost(cost, 0.5, step=0.5)
    cost.set(xlabel=PRIOR_LABEL, ylabel="Error Rate", yticks=[0, 0.25, 0.5])
    _draw_lines(cost, stats, look, True)
    return (
        fig,
        (
            f"左为 {len(stats['lines'])} 个不同决策点及 ROC 上凸包，含两种恒定预测；右为等代价下随部署正类先验变化的错误率。"
            "细线两端依次为假阳性率和假阴性率，粗线是逐点下包络。按原图右轴仅显示 0 至 0.5，"
            "候选线超出部分可查审计。包络是已知条件下的事后下界，不是用测试集选出的可部署结果。"
        ),
        stats,
    )


def plot_sampling_cost(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Contrast empirical resampling envelopes with, not including, constant rules."""
    stats = sampling_summary(frame)
    fig, axes = panels(2, 2, (3.56, 3.28), look)
    ymax = max(max(block["envelope"]["cost"]) for block in stats["panels"].values())
    limit = 0.5 if ymax <= 0.5 else 1
    for ax, report in zip(axes, stats["panels"].values()):
        frame_cost(ax, limit)
        ax.set(xlabel=COST_LABEL, ylabel=COST_AXIS)
        _draw_lines(ax, report, look, False)
        ax.plot([0, 0.5, 1], [0, 0.5, 0], color=look.color(0), lw=0.58, zorder=2)
        dense = (
            min(np.diff(stats["pc"])) < 0.065 or min(stats["pc"]) < 0.04 or max(stats["pc"]) > 0.94
        )
        envelope = report["envelope"]
        for i, (x, ratio) in enumerate(zip(stats["pc"], RATIOS)):
            if dense:
                # Preserve the exact x positions, including on extreme priors.
                # Offset the labels vertically instead of jittering the data.
                y = (0.045 + 0.082 * i) * limit
                side = 1 if x < 0.5 else -1
                ax.annotate(
                    str(ratio),
                    xy=(x, y),
                    xytext=(13 * side, 0),
                    textcoords="offset points",
                    ha="left" if side > 0 else "right",
                    va="center",
                    fontsize=7,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": look.color(0),
                        "lw": 0.7,
                        "shrinkA": 1,
                        "shrinkB": 0,
                    },
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                    color=look.color(0),
                    zorder=4,
                )
                continue
            cost = np.interp(x, envelope["x"], envelope["cost"])
            pointer = max(0.1 * limit, min(0.19 * limit, 0.84 * min(cost, x, 1 - x)))
            ax.annotate(
                "",
                xy=(x, pointer),
                xytext=(x, 0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "mutation_scale": 8,
                    "color": look.color(0),
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "lw": 0.8,
                },
            )
            ax.annotate(
                str(ratio),
                (x, 0.045 * limit),
                xytext=(3, 0),
                textcoords="offset points",
                color=look.color(0),
                fontsize=7,
            )
    return (
        fig,
        (
            f"左为过采样，右为欠采样。每条细线代表一个训练采样比例，粗线仅取该组实测分类器的下包络；"
            f"三角形为两种恒定预测的较优界。部署正类先验为 {stats['prior']:.5g}，"
            "箭头从左到右为误报与漏报代价比 10、5、2、1。"
            f"纵轴上限为 {limit:g}，候选线完整端点另存审计。仅在粗线低于三角形时优于两个恒定预测。"
        ),
        stats,
    )
