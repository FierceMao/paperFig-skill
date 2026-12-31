"""Visualize observed self-paced majority subsets and overlap stress tests."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator

from .data import require, unit, validate
from .layout import log_ticks
from .panels import complete, frame_axes, integers, legend, panels, stroke
from .style import Look

COVARIANCE = (0.05, 0.10, 0.15)


def hardness_bins(frame: pd.DataFrame) -> dict:
    """Aggregate ten fixed bins; each ID has the same hardness across counterfactual subsets."""
    d = validate(frame, "id hardness# alpha0# alpha01# alpha_inf#", "id")
    unit(d.hardness)
    masks = {"original": np.ones(len(d), dtype=bool)}
    for name in ("alpha0", "alpha01", "alpha_inf"):
        require(d[name].isin([0, 1]).all(), "Selection flags must be binary")
        masks[name] = d[name].astype(bool).to_numpy()
    sizes = {int(v.sum()) for key, v in masks.items() if key != "original"}
    require(
        len(sizes) == 1 and 0 < min(sizes) < len(d), "Use three equal, nonempty undersample budgets"
    )
    h = d.hardness.to_numpy()
    # Boundaries are right-open except for the last bin, which includes exactly 1.
    idx = np.minimum(np.floor(h * 10).astype(int), 9)
    result = {}
    for name, keep in masks.items():
        n = np.bincount(idx[keep], minlength=10)
        weight = np.bincount(idx[keep], weights=h[keep], minlength=10)
        result[name] = {"count": n.tolist(), "contribution": weight.tolist()}
    return result


def plot_hardness(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show counts and sums of hardness without inventing a sampling procedure."""
    result = hardness_bins(frame)
    fig = plt.figure(figsize=(13.15, 2.33), layout="constrained")
    pairs = fig.subfigures(1, 4, wspace=0.032)
    x = np.arange(1, 11)
    captions = ["(a) Original majority", "(b) α = 0", "(c) α = 0.1", "(d) α → ∞"]
    # A different log baseline per mask would change the apparent bar height.
    bounds = {}
    for key in ("count", "contribution"):
        values = np.asarray([r[key] for r in result.values()])
        require((values > 0).any(axis=1).all(), f"No positive {key} for a logarithmic panel")
        smallest = values[values > 0].min()
        bottom = min(1.0, 10.0 ** np.floor(np.log10(smallest)))
        if bottom >= smallest * 0.95:
            bottom /= 10
        bounds[key] = (bottom, 10.0 ** np.ceil(np.log10(values.max() * 1.12)))
    for pair, caption, rec in zip(pairs, captions, result.values()):
        axes = pair.subplots(1, 2)
        pair.supxlabel(caption, fontsize="medium")
        for i, key in enumerate(("count", "contribution")):
            ax = axes[i]
            frame_axes(ax, look)
            values = np.asarray(rec[key])
            mask = values > 0
            baseline, ceiling = bounds[key]
            ax.set_yscale("log")
            log_ticks(ax.yaxis)
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.bar(
                x[mask],
                values[mask] - baseline,
                bottom=baseline,
                color=[look.color(int(k) - 1) for k in x[mask]],
                width=0.77,
            )
            ax.set(
                xticks=x,
                xlim=(0.4, 10.6),
                ylim=(baseline, ceiling),
                ylabel=("Population", "Hardness\nContribution")[i],
                xlabel="# Bin",
            )
            ax.tick_params(axis="both", which="major", length=1.5, pad=1.1, labelsize="xx-small")
            ax.tick_params(which="minor", length=0)
            if look.spec["grid"]:
                ax.grid(
                    axis="y", which="both", ls=":", lw=0.42, color=look.spec["muted"], alpha=0.72
                )

    return (
        fig,
        (
            "四对面板依次为原多数类和自步因子为 0、0.1、趋于无穷时的实测子集。"
            "每对左图为各难度箱样本数，右图为箱内难度总和。同类纵轴共享对数刻度，零值不画柱，实际数值保留在审计文件中。"
        ),
        result,
    )


def plot_overlap_auc(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Retain the logged test AUCPRC at matched checkerboard iterations."""
    d = validate(frame, "cov# method iteration# aucprc# majority_n# minority_n#")
    require(set(d["cov"]) == set(COVARIANCE), "Use covariance multipliers 0.05, 0.10, 0.15")
    require(set(d.method) == {"SPE", "Cascade"}, "Compare SPE and Cascade")
    unit(d.aucprc)
    complete(d, "cov method iteration")
    for col in ("iteration", "majority_n", "minority_n"):
        integers(d[col], 1)
    for col in ("majority_n", "minority_n"):
        require(d[col].nunique() == 1, "Keep counts and imbalance fixed across overlap levels")
    require(d.majority_n.iloc[0] > d.minority_n.iloc[0], "Need a majority and minority class")
    steps = sorted(d.iteration.unique().tolist())
    require(len(steps) >= 2, "Need at least two checkpoints")
    fig, axes = panels(3, 3, (2.66, 2.46), look)
    stats = {
        "iterations": steps,
        "majority_n": int(d.majority_n.iloc[0]),
        "minority_n": int(d.minority_n.iloc[0]),
        "aucprc": {},
    }
    for i, (ax, cov) in enumerate(zip(axes, COVARIANCE)):
        record = {}
        for j, name in enumerate(["SPE", "Cascade"]):
            b = d[(d.method == name) & (d["cov"] == cov)].sort_values("iteration")
            record[name] = b.aucprc.tolist()
            ax.plot(
                steps,
                b.aucprc,
                label=name,
                lw=1.05,
                **stroke(look, j, name, line="--" if j else "-", marker=""),
            )
        stats["aucprc"][f"{cov:.2f}"] = record
        ax.set(xlabel=f"# Iteration\n({chr(97 + i)}) cov = {cov:.2f}", ylabel="AUCPRC")
        ax.spines[["top", "right"]].set_visible(False)
        legend(ax, loc="best", title="Method", frameon=False, fontsize="x-small")
    return (
        fig,
        (
            "在多数类与少数类训练样本数均固定的棋盘格实验中，按高斯分量的协方差系数分栏。"
            "每条线连接同一方法在给定迭代次数的实测测试集 AUCPRC；各面板纵轴独立。"
        ),
        stats,
    )
