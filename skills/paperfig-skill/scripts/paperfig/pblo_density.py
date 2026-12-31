"""PBLO manuscript, Figs. 4 and 6: descriptive density, not model scores."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import constant, frame_axes, legend, limits, point_blocks
from .style import Look, lighten

LEVELS = (0.005, 0.045, 0.10, 0.19, 0.32, 0.49, 0.70, 1.01)
RAMPS = (
    ("#EFF5F9", "#DAEAF3", "#BDD6E6", "#96BAD4", "#6E9CC0", "#4B80A8", "#2F638E"),
    ("#F8E8DB", "#F2D2BE", "#E9B08E", "#DC8964", "#C86445", "#AA4935", "#843227"),
)
LOCAL, VISUAL, MARGINAL, BIAS = 0.135, 0.19, 0.18, 0.76


def kernel(grid: np.ndarray, points: np.ndarray, h: float) -> np.ndarray:
    """Return the Gaussian factor; its constant cancels in peak scaling."""
    return np.exp(-0.5 * ((grid[:, None] - points[None, :]) / h) ** 2)


def surface(points: np.ndarray, x: np.ndarray, y: np.ndarray, h: float) -> np.ndarray:
    """Evaluate an isotropic Gaussian KDE in chunks, then rescale per group."""
    field = np.zeros((len(y), len(x)))
    for start in range(0, len(points), 1024):
        chunk = points[start : start + 1024]
        field += kernel(y, chunk[:, 1], h) @ kernel(x, chunk[:, 0], h).T
    field -= field.min()
    return field / field.max() if field.max() > 0 else field


def profile(points: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Match the separate peak normalization of the one-dimensional traces."""
    result = np.zeros_like(grid, dtype=float)
    if len(points) < 2:
        return result
    for start in range(0, len(points), 1024):
        result += kernel(grid, points[start : start + 1024], MARGINAL).sum(axis=1)
    return result / result.max() if result.max() > 0 else result


def density(block: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> tuple:
    """Separate local ownership from the broader contour intensity."""
    xy = block[["x", "y"]].to_numpy(float)
    majority = block.role.eq("majority").to_numpy()
    neg, pos = xy[majority], xy[~majority]
    positive = surface(pos, x, y, LOCAL) / BIAS > surface(neg, x, y, LOCAL)
    levels = surface(neg, x, y, VISUAL) + surface(pos, x, y, VISUAL)
    require(levels.max() > 0, "KDE underflow: check the coordinate scale")
    levels /= levels.max()
    return positive, levels


def _background(
    ax: plt.Axes, block: pd.DataFrame, x: np.ndarray, y: np.ndarray, look: Look, kind: str
) -> dict:
    """Paint each side independently; an uncolored cell has low coverage."""
    pos, level = density(block, x, y)
    covered = level > LEVELS[0]
    original = look.source_colors(kind) and not look.spec["roles"]
    ax.set_facecolor("#F8F2E5" if original and kind == "pblo_density" else "white")
    for i, key in enumerate(("majority", "minority")):
        color = look.spec["roles"].get(key, {}).get("color", look.color(i))
        colors = RAMPS[i] if original else [lighten(color, v) for v in np.linspace(0.94, 0.12, 7)]
        mask = covered & (pos == bool(i))
        if mask.any():
            ax.contourf(
                x,
                y,
                np.ma.masked_where(~mask, level),
                levels=LEVELS,
                colors=colors,
                antialiased=False,
                zorder=0,
            )
    ax.contour(
        x,
        y,
        level,
        levels=LEVELS[1:-1],
        colors="#F6F1E6" if original else "white",
        linewidths=0.5,
        alpha=0.42,
        zorder=1,
    )
    return {"covered_cells": int(covered.sum()), "positive_cells": int((covered & pos).sum())}


def plot_density(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render supplied aligned coordinates without fitting or inventing a classifier."""
    marginal = kind == "pblo_marginal"
    data = validate(frame, "method role x# y#" + (" gmean#" if "gmean" in frame else ""))
    if "gmean" in data:
        require(not marginal, "Fig. 6 has no G-mean annotation; omit gmean")
        unit(data.gmean)
        constant(data, "method", "gmean")
    blocks = point_blocks(data)
    require(len(blocks) <= 26, "Split into at most 26 panels")
    cols = min(3, len(blocks))
    rows = math.ceil(len(blocks) / cols)
    fig = plt.figure(figsize=(cols * 3.6, rows * 3.25))
    grid = fig.add_gridspec(
        rows,
        cols,
        hspace=0.27 if marginal else 0.14,
        wspace=0.21 if marginal else 0.145,
        left=0.055,
        right=0.99,
        top=0.965,
        bottom=0.09,
    )
    x, y = (np.linspace(*limits(data[col]), 180) for col in ("x", "y"))
    info = {
        "grid": [180, 180],
        "extent": [x[0], x[-1], y[0], y[-1]],
        "levels": list(LEVELS),
        "local_bandwidth": LOCAL,
        "visual_bandwidth": VISUAL,
        "positive_divisor": BIAS,
        "marginal_bandwidth": MARGINAL if marginal else None,
        "methods": {},
    }
    for index, (method, block) in enumerate(blocks):
        if marginal:
            sub = grid[index].subgridspec(
                2,
                2,
                width_ratios=(0.78, 0.22),
                height_ratios=(0.22, 0.78),
                hspace=0.02,
                wspace=0.02,
            )
            ax, top, right = (fig.add_subplot(sub[k]) for k in (2, 0, 3))
            top.set_axis_off()
            right.set_axis_off()
            top.set_title(method, pad=1, fontweight="bold")
            top.set(xlim=(x[0], x[-1]), ylim=(0, 1.04))
            right.set(ylim=(y[0], y[-1]), xlim=(0, 1.04))
            ax.set(xlabel="Feature 1", ylabel="Feature 2")
            ax.tick_params(length=2, pad=1, labelsize="small")
        else:
            ax = fig.add_subplot(grid[index])
            ax.set(xticks=[], yticks=[], xlabel=f"({chr(97 + index)}) {method}")
        frame_axes(ax, look)
        metrics = _background(ax, block, x, y, look, kind)
        if "gmean" in data:
            metrics["gmean"] = float(block.gmean.iloc[0])
            ax.text(
                0.02,
                0.975,
                f"G-mean:{metrics['gmean']:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize="small",
            )
        for i, role in enumerate(("majority", "minority", "synthetic")):
            points = block.loc[block.role == role, ["x", "y"]].to_numpy(float)
            metrics[role] = len(points)
            if not len(points):
                continue
            override = look.spec["roles"].get(role, {})
            color = override.get("color", look.color(i))
            marker = override.get(
                "marker", ("o", "^", "s")[i] if look.spec["palette"] == "mono" else "o"
            )
            ax.scatter(
                *points.T,
                s=(6, 10, 13)[i] * (look.spec["marker_size"] / 4) ** 2,
                marker=marker,
                facecolor=color,
                edgecolor="white" if i < 2 else "#4d4d4d",
                linewidths=0.42 if marginal else (0.25, 0.28, 0.42)[i],
                zorder=4,
                alpha=0.88 if marginal else (0.9, 0.96, 0.86)[i],
                label=role.capitalize(),
            )
            if marginal:
                gx, gy = np.linspace(x[0], x[-1], 240), np.linspace(y[0], y[-1], 240)
                top.plot(
                    gx, profile(points[:, 0], gx), color=color, lw=look.spec["line_width"] * 0.9
                )
                right.plot(
                    profile(points[:, 1], gy), gy, color=color, lw=look.spec["line_width"] * 0.9
                )
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        legend(
            ax,
            loc="lower left",
            fontsize=look.spec["font_size"] * 0.62,
            handlelength=0.9,
            borderaxespad=0.25,
            framealpha=0.72,
        )
        info["methods"][method] = metrics
    note = "各面板共用二维坐标；底色表示多数类与少数类（含合成点）的相对核密度区域，不代表分类器决策或后验概率。"
    if marginal:
        note += "上方与右侧曲线按各组自身峰值缩放，不能据此比较样本量。"
    elif "gmean" in data:
        note += "左上角 G-mean 取自外部评估。"
    return fig, note, info
