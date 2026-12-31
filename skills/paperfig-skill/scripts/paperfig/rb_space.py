"""Render realized RB-CCR point sets without running or reverse-engineering a sampler."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .data import require, validate
from .panels import panels
from .resampling import potential
from .style import Look

WIDTHS = [0.1, 0.25, 0.5, 1.0]
REGIONS = ["LEH", "H", "E", "L"]
SAMPLERS = ["Original", "SMOTE", "Bord", "RBO", "CCR", "RB-CCR"]
ROLES = ["majority", "minority", "synthetic"]


def _space(ax: plt.Axes, data: pd.DataFrame, look: Look, *, fixed: bool) -> tuple:
    """Fix the coordinate frame from original data only, with a 5% margin."""
    original = data.loc[data.role != "synthetic", ["x", "y"]].to_numpy(float)
    extent = np.ptp(original, axis=0)
    require(np.all(extent > 0), "Both coordinates must vary")
    if fixed:
        low, high = np.full(2, -0.05), np.full(2, 1.05)
    else:
        low = original.min(axis=0) - 0.05 * extent
        high = original.max(axis=0) + 0.05 * extent
    ax.set(
        xticks=[], yticks=[], facecolor="#eeeeee", xlim=(low[0], high[0]), ylim=(low[1], high[1])
    )
    ax.set_box_aspect(1)
    for spine in ax.spines.values():
        spine.set_color("#161921" if look.spec["palette"] == "source" else look.spec["ink"])
        spine.set_linewidth(0.52)
    outside = (
        (data[["x", "y"]].to_numpy(float) < low) | (data[["x", "y"]].to_numpy(float) > high)
    ).any(axis=1)
    result = {
        "xlim": ax.get_xlim(),
        "ylim": ax.get_ylim(),
        "points": data.role.value_counts().to_dict(),
        "outside_window": data.loc[outside, "role"].value_counts().to_dict(),
    }
    return result, low, high


def _points(ax: plt.Axes, data: pd.DataFrame, look: Look) -> None:
    """Use the minority fill twice, distinguishing new points by the dark edge."""
    for j, role in enumerate(ROLES):
        points = data[data.role == role]
        if points.empty:
            continue
        override = look.spec["roles"].get(role, {})
        marker = "o" if look.spec["palette"] != "mono" else ("o", "^", "s")[j]
        marker = override.get("marker", marker)
        edge = "#262223" if role == "synthetic" else "#F2F2F2"
        kw = {} if marker in {"x", "+"} else {"edgecolors": edge}
        ax.scatter(
            points.x,
            points.y,
            marker=marker,
            s=look.spec["marker_size"] ** 2 * 0.64,
            color=override.get("color", look.color(min(j, 1))),
            lw=0.37,
            alpha=0.9,
            **kw,
        )


def _contours(
    ax: plt.Axes,
    minority: np.ndarray,
    gamma: float,
    low: np.ndarray,
    high: np.ndarray,
    kind: str,
    look: Look,
) -> dict:
    """Sum only original minority kernels on the 151 × 151 author grid."""
    x, y = np.linspace(low, high, 151).T
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    phi = potential(grid, minority, np.ones(len(minority), bool), gamma).reshape(len(y), len(x))
    require(phi.max() > phi.min(), "Constant potential; check coordinate scale")
    palette = plt.get_cmap("viridis") if look.source_colors(kind) else look.heatmap()
    lines = ax.contour(x, y, phi, cmap=palette, linewidths=0.61)
    return {"grid": [len(x), len(y)], "levels": lines.levels.tolist(), "maximum": float(phi.max())}


def plot_potential(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display the same training set at four scales, excluding synthesized samples."""
    data = validate(frame, "id role x# y#", "id")
    require(set(data.role) == set(ROLES[:2]), "Need original points of both classes")
    minor = data.loc[data.role == "minority", ["x", "y"]].to_numpy(float)
    fig, axes = panels(4, 4, (2.42, 2.69), look)
    info = {}
    for i, (ax, gamma) in enumerate(zip(axes, WIDTHS)):
        stats, low, high = _space(ax, data, look, fixed=False)
        _points(ax, data, look)
        stats.update(_contours(ax, minor, gamma, low, high, kind, look))
        ax.set_xlabel(f"({chr(97 + i)})  γ = {gamma}")
        info[str(gamma)] = stats
    return (
        fig,
        (
            "固定原始训练点，等高线仅对少数类径向核贡献求和。各面板 γ 依次为 0.1、0.25、0.5 和 1.0，"
            "在原始范围外扩 5% 的 151×151 网格上分别自动选取等值级。"
        ),
        info,
    )


def _validate_points(data: pd.DataFrame, key: str, levels: list) -> list[pd.DataFrame]:
    """Keep original IDs paired and never infer a generated sample from point order."""
    require(set(data[key]) == set(levels), f"Expected {key}: {levels}")
    blocks = [data.loc[data[key] == level] for level in levels]
    base = blocks[0].loc[blocks[0].role != "synthetic"].set_index("id").sort_index()
    require(
        base.role.eq("majority").sum() > base.role.eq("minority").sum() > 0,
        "Need two imbalanced classes",
    )
    for level, block in zip(levels, blocks):
        roles = ROLES[:2] if level == "Original" else ROLES
        require(set(block.role) == set(roles), f"Missing or unexpected point roles in {level}")
        original = block.loc[block.role != "synthetic"].set_index("id").sort_index()
        require(original.role.equals(base.role), "Original IDs and classes must match")
        rigid = key == "region" or level in SAMPLERS[:4]
        rows = base.role.isin(ROLES[:2] if rigid else ["minority"])
        require(
            np.allclose(
                original.loc[rows, ["x", "y"]], base.loc[rows, ["x", "y"]], rtol=0, atol=1e-8
            ),
            "Only cleaning stages may move original majority points",
        )
        if key != "method":
            centers = block.role.eq("minority")
            require(
                (block.loc[centers, "radius"] > 0).all()
                and (block.loc[~centers, "radius"] == 0).all(),
                "Provide positive radii only for original minority seeds and zero elsewhere",
            )
            coords = block.loc[centers, ["x", "y"]].to_numpy(float)
            radii = block.loc[centers, "radius"].to_numpy(float)
            candidates = block.loc[block.role == "synthetic", ["x", "y"]].to_numpy(float)
            for start in range(0, len(candidates), 512):
                distance = cdist(candidates[start : start + 512], coords)
                require(
                    (distance <= radii + 1e-8).any(axis=1).all(),
                    "Generated point outside all seed spheres",
                )
            if key == "region":
                require(
                    np.allclose(original.radius, base.radius, atol=1e-8, rtol=0),
                    "Region choice must not change the cleaning radii",
                )
    return blocks


def plot_spaces(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot reported cleaning, region or method outputs, without inventing samples."""
    key, levels, extra, ncols, note = {
        "rb_spheres": (
            "energy",
            WIDTHS,
            "energy# radius#",
            4,
            "各档使用对应清洗后的多数类位置；灰色圆盘表示原始少数类种子的作用范围。",
        ),
        "rb_regions": (
            "region",
            REGIONS,
            "region radius#",
            4,
            "固定原始点和能量 0.5 的球半径，γ 为 0.25。仅切换生成区域；多数类仍用清洗前位置。",
        ),
        "rb_methods": (
            "method",
            SAMPLERS,
            "method",
            3,
            "同一归一化坐标系；前四图保留原始点，CCR 与 RB-CCR 允许移动多数类。",
        ),
    }[kind]
    data = validate(frame, "id role x# y# " + extra, key + " id")
    blocks = _validate_points(data, key, levels)
    fig, axes = panels(len(levels), ncols, (2.5, 2.78) if ncols == 4 else (2.83, 3.06), look)
    info = {}
    offscreen = 0
    for i, (ax, level, block) in enumerate(zip(axes, levels, blocks)):
        stats, low, high = _space(ax, block, look, fixed=key != "region")
        require(
            sum(stats["outside_window"].values()) < len(block),
            f"No point inside the {level} viewport; check coordinate units",
        )
        offscreen += sum(stats["outside_window"].values())
        if key != "method":
            seeds = block[block.role == "minority"]
            for row in seeds.itertuples():
                ax.add_patch(
                    Circle((row.x, row.y), row.radius, color=look.spec["ink"], alpha=0.2, lw=0.36)
                )
            stats["radius_min_max"] = [float(seeds.radius.min()), float(seeds.radius.max())]
        _points(ax, block, look)
        if key == "region":
            stats.update(
                _contours(ax, seeds[["x", "y"]].to_numpy(float), 0.25, low, high, kind, look)
            )
        label = (
            f"energy = {level}"
            if key == "energy"
            else "original data"
            if level == "Original"
            else level
        )
        ax.set_xlabel(f"({chr(97 + i)})  {label}")
        info[str(level)] = stats
    note += " 浅边为原始点，深边为合成点。"
    if offscreen:
        note += f" 按原图窗口绘制，跨面板共 {offscreen} 个点中心在窗口外，分组数量见审计记录。"
    return fig, note, info
