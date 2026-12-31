"""Observed samples, decision surfaces, marginals and overlap diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .data import grid, require, unit, validate
from .layout import legend, log_ticks, panel, panels
from .style import Look, lighten


def plot_spatial(frame: pd.DataFrame, kind: str, _: str, look: Look) -> tuple:
    """Draw observations in a supplied common plane and optionally a model grid."""
    point_scale = (look.spec["marker_size"] / 4) ** 2
    d = validate(frame, "method role x# y#")
    role_styles = look.roles()
    roles = set(d.role)
    allowed = set(role_styles) | ({"grid"} if kind == "boundary" else set())
    require(roles <= allowed, f"Unknown roles for {kind}: {roles - allowed}")
    methods = d.method.unique()
    fig, axes = panels(
        len(methods), cols=2 if kind == "marginal" else 3, h=2.8 if kind == "marginal" else 2.25
    )
    bins = [np.histogram_bin_edges(d[c], bins=18) for c in ("x", "y")]
    margins = []
    counts = {}
    grid_axes = None
    for i, (method, ax) in enumerate(zip(methods, axes)):
        sub = d[d.method == method]
        require({"majority", "minority"} <= set(sub.role), "Both original roles required")
        counts[method] = sub.loc[sub.role != "grid", "role"].value_counts().to_dict()
        if kind == "boundary":
            g = validate(sub[sub.role == "grid"], "score#", "x y")
            unit(g.score)
            matrix = grid(g, "y", "x", "score").sort_index().sort_index(axis=1)
            require(min(matrix.shape) >= 2, "Need at least a 2 by 2 score grid")
            axes_key = (tuple(matrix.index), tuple(matrix.columns))
            if grid_axes is None:
                grid_axes = axes_key
            require(grid_axes == axes_key, "Use identical grid coordinates for all methods")
            ax.contourf(
                matrix.columns,
                matrix.index,
                matrix,
                levels=[-0.01, 0.5, 1.01],
                colors=[lighten(role_styles[r][1], 0.89) for r in ("majority", "minority")],
            )
            if g.score.min() < 0.5 < g.score.max():
                ax.contour(
                    matrix.columns,
                    matrix.index,
                    matrix,
                    levels=[0.5],
                    colors=[look.spec["ink"]],
                    linewidths=0.85,
                )
        if kind == "marginal":
            slot = ax.get_subplotspec()
            ax.remove()
            layout = slot.subgridspec(
                2, 2, height_ratios=[1, 4], width_ratios=[4, 1], hspace=0.04, wspace=0.04
            )
            ax = fig.add_subplot(layout[1, 0])
            top = fig.add_subplot(layout[0, 0], sharex=ax)
            right = fig.add_subplot(layout[1, 1], sharey=ax)
            for a in (top, right):
                a.set_axis_off()
            margins.append((top, right))
            panel(top, i, method)
        else:
            panel(ax, i, method)
        for role, (mark, color, _) in role_styles.items():
            part = sub[sub.role == role]
            if part.empty:
                continue
            size = 9 if role == "majority" else 36 if "proto" in role else 17
            ax.scatter(
                part.x,
                part.y,
                s=size * point_scale,
                marker=mark,
                color=color,
                alpha=0.55 if role == "majority" else 0.93,
                linewidths=0.85 if mark in "+x" else 0.25,
                rasterized=len(part) > 5000,
            )
            if kind == "marginal" and role in ("majority", "minority", "synthetic"):
                for val, edges, marginal, direction in zip(
                    (part.x, part.y), bins, (top, right), ("vertical", "horizontal")
                ):
                    heights, _edges = np.histogram(val, bins=edges, density=True)
                    marginal.stairs(
                        heights,
                        edges,
                        color=color,
                        orientation=direction,
                        linewidth=look.spec["line_width"] * 0.7,
                    )
        ax.set(xlabel="Feature 1", ylabel="Feature 2")
        for dim, edges in enumerate(bins):
            pad = 0.04 * (edges[-1] - edges[0])
            setter = ax.set_xlim if dim == 0 else ax.set_ylim
            setter(edges[0] - pad, edges[-1] + pad)
    if margins:
        top_max = max(a.get_ylim()[1] for a, _ in margins)
        right_max = max(a.get_xlim()[1] for _, a in margins)
        for a, b in margins:
            a.set_ylim(0, top_max)
            b.set_xlim(0, right_max)
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            ls="",
            color=tint,
            label=label,
            markersize=look.spec["marker_size"] + 1,
        )
        for role, (marker, tint, label) in role_styles.items()
        if role in roles
    ]
    legend(fig, look, handles=handles, ncols=min(len(handles), 4))
    note = {
        "samples": "各面板采用相同的坐标范围，符号区分样本来源。",
        "boundary": "底色为各方法二维网格上少数类得分以 0.5 分界的区域，深线标出跨越该阈值的位置。",
        "marginal": "边缘阶梯线为按组归一化的概率密度直方图，横纵方向各共用 18 个等宽箱。",
    }[kind]
    return fig, note + "图中位置仅描述给定二维坐标。", {"sample_counts": counts}


def plot_overlap(frame: pd.DataFrame, _kind: str, _ref: str, look: Look) -> tuple:
    """Pair two different measures without using a dual y-axis."""
    point_scale = (look.spec["marker_size"] / 4) ** 2
    d = validate(frame, "dataset ir_before# ir_after# r_before# r_after#", "dataset")
    for col in ("r_before", "r_after"):
        unit(d[col])
    require((d[["ir_before", "ir_after"]] > 0).all().all(), "IR must be positive")
    d = d.sort_values("r_before", ascending=False)
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(7.15, max(2.65, 1.1 + 0.23 * len(d))), layout="constrained"
    )
    y = np.arange(len(d))
    for i, (ax, key, label) in enumerate(
        zip(axes, ("ir", "r"), ("Imbalance ratio", "Augmented overlap"))
    ):
        left, right = d[key + "_before"], d[key + "_after"]
        ax.hlines(y, left, right, color=look.spec["muted"], lw=look.spec["line_width"])
        ax.scatter(
            left,
            y,
            edgecolors=look.colors[0],
            facecolors="white",
            s=23 * point_scale,
            label="Before",
            zorder=3,
        )
        ax.scatter(
            right, y, marker="D", color=look.colors[1], s=18 * point_scale, label="After", zorder=4
        )
        panel(ax, i, label)
        ax.grid(look.spec["grid"], axis="x")
        ax.set_xlabel("IR (log scale)" if i == 0 else r"$R_{\mathrm{aug}}$", parse_math=True)
        if i == 0:
            ax.set_xscale("log")
            log_ticks(
                ax.xaxis,
                dense=d[["ir_before", "ir_after"]].max().max()
                / d[["ir_before", "ir_after"]].min().min()
                <= 100,
            )
            ax.set_yticks(y, d.dataset)
            ax.invert_yaxis()
        else:
            ax.set_xlim(-0.03, 1.03)
        ax.margins(y=0.09)
    legend(fig, look, *axes[0].get_legend_handles_labels(), ncols=2)
    return (
        fig,
        (
            f"共 {len(d)} 个数据集，按重采样前的增广重叠率降序排列。"
            "空心圆和实心菱形分别表示重采样前后观测值，线段连接同一数据集。"
            "左图为不平衡比（对数轴），右图为增广重叠率。"
        ),
        {},
    )
