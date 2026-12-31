"""Spatial paper recipes for radial undersampling, local difficulty and CHRE."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial.distance import cdist

from .data import require, validate
from .panels import legend, limits, panels, point_blocks
from .style import Look

GAMMAS = (1.0, 2.5, 5.0, 10.0, 25.0)


def potential(query: np.ndarray, xy: np.ndarray, majority: np.ndarray, gamma: float) -> np.ndarray:
    """Evaluate signed RBF sums with bounded working memory."""
    require(gamma > 0, "gamma must be positive")
    signs = np.where(majority, 1.0, -1.0)
    scores = np.empty(len(query))
    for start in range(0, len(query), 512):
        d2 = cdist(query[start : start + 512], xy, "sqeuclidean")
        scores[start : start + len(d2)] = np.exp(-d2 / gamma**2) @ signs
    return scores


def undersample(xy: np.ndarray, majority: np.ndarray, gamma: float) -> list[int]:
    """Apply Algorithm 1 at ratio 1, updating potentials after every removal."""
    idx = np.flatnonzero(majority)
    count = 2 * len(idx) - len(xy)
    require(
        count > 0 and len(idx) < len(xy), "RBU requires a strict majority and nonempty minority"
    )
    scores = potential(xy[idx], xy, majority, gamma)
    removed = []
    for _ in range(count):
        j = int(np.argmax(scores))
        removed.append(int(idx[j]))
        scores[j] = -np.inf
        scores -= np.exp(-np.square(xy[idx] - xy[idx[j]]).sum(axis=1) / gamma**2)
    return removed


def _scatter(ax, xy: np.ndarray, majority: np.ndarray, look: Look, size: float) -> None:
    """Keep majority red, minority blue and a fine light edge in source mode."""
    for i, mask in enumerate((majority, ~majority)):
        role = ("majority", "minority")[i]
        override = look.spec["roles"].get(role, {})
        marker = "^" if i and look.spec["palette"] == "mono" else "o"
        ax.scatter(
            *xy[mask].T,
            s=size * (look.spec["marker_size"] / 4) ** 2,
            marker=override.get("marker", marker),
            c=override.get("color", look.color(i)),
            edgecolors="white",
            linewidths=0.27,
            zorder=2,
        )


def plot_rbu(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Vary gamma on fixed two-dimensional training data, never a test set."""
    data = validate(frame, "id role x# y#", "id")
    require(data.role.isin(["majority", "minority"]).all(), "Use only original training samples")
    require(len(data) <= 5000, "Use a small 2-D illustration; do not silently subsample")
    xy = data[["x", "y"]].to_numpy(float)
    majority = data.role.eq("majority").to_numpy()
    fig, axes = panels(10, 5, (1.97, 2.19), look)
    gx, gy = [np.linspace(*limits(data[k]), 110) for k in ("x", "y")]
    mesh = np.column_stack([a.ravel() for a in np.meshgrid(gx, gy)])
    colors = [
        look.spec["roles"].get(role, {}).get("color", look.color(i))
        for i, role in enumerate(("majority", "minority"))
    ]
    cmap = LinearSegmentedColormap.from_list("signed", [colors[1], "#eeeeee", colors[0]])
    info = {"ratio": 1, "gamma": list(GAMMAS), "removed_ids": {}, "potential_bound": {}}
    for i, gamma in enumerate(GAMMAS):
        ax, b = axes[i], axes[i + 5]
        removed = undersample(xy, majority, gamma)
        field = potential(mesh, xy, majority, gamma).reshape(len(gy), len(gx))
        bound = max(float(abs(field).max()), np.finfo(float).eps)
        ax.imshow(
            field,
            origin="lower",
            extent=(gx[0], gx[-1], gy[0], gy[-1]),
            aspect="auto",
            cmap=cmap,
            vmin=-bound,
            vmax=bound,
            alpha=0.78,
        )
        _scatter(ax, xy, majority, look, 9)
        ax.scatter(
            *xy[removed].T,
            s=11 * (look.spec["marker_size"] / 4) ** 2,
            edgecolors="black",
            facecolors="none",
            linewidths=0.47,
            zorder=3,
        )
        keep = np.ones(len(xy), bool)
        keep[removed] = False
        _scatter(b, xy[keep], majority[keep], look, 9)
        for pane in (ax, b):
            pane.set(
                xlim=(gx[0], gx[-1]),
                ylim=(gy[0], gy[-1]),
                xticks=[],
                yticks=[],
                facecolor="#eeeeee",
            )
        info["removed_ids"][str(gamma)] = data.id.iloc[removed].tolist()
        info["potential_bound"][str(gamma)] = bound
    return (
        fig,
        (
            "从左至右 γ 为 1、2.5、5、10、25。上排为初始互类势场，黑圈为迭代选中的多数类点；"
            "下排为等量化后保留的样本。每列色阶以零为中心独立缩放。"
        ),
        info,
    )


def difficulty_index(xy: np.ndarray, majority: np.ndarray) -> tuple[float, list]:
    """Mean majority fraction in five non-self neighbors of each minority point."""
    require(
        len(xy) >= 6 and majority.any() and not majority.all(), "Need both classes and >=6 points"
    )
    rows = np.flatnonzero(~majority)
    require(len(rows) < majority.sum(), "Check minority role labels")
    counts = []
    for start in range(0, len(rows), 256):
        sub = rows[start : start + 256]
        dist = cdist(xy[sub], xy, "sqeuclidean")
        dist[np.arange(len(sub)), sub] = np.inf
        nn = np.argsort(dist, axis=1, kind="stable")[:, :5]
        counts.extend(majority[nn].sum(axis=1).tolist())
    return float(np.mean(counts) / 5), counts


def plot_difficulty(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show increasing five-neighbor difficulty of supplied 2-D scenarios."""
    data = validate(frame, "scenario id x# y# role", "scenario id")
    require(
        data.role.isin(["majority", "minority"]).all(), "Use original labeled observations only"
    )
    ordered = []
    for name, group in data.groupby("scenario", sort=False):
        xy = group[["x", "y"]].to_numpy(float)
        mask = group.role.eq("majority").to_numpy()
        score, counts = difficulty_index(xy, mask)
        ordered.append((score, name, xy, mask, counts))
    ordered.sort(key=lambda t: t[0])
    require(len(ordered) <= 26, "Use <=26 scenarios")
    fig, axes = panels(len(ordered), 4, (2.3, 2.48), look)
    info = {}
    for i, (score, name, xy, mask, counts) in enumerate(ordered):
        ax = axes[i]
        _scatter(ax, xy, mask, look, 6)
        ax.set(
            xticks=[], yticks=[], facecolor="#eeeeee", xlabel=f"({chr(97 + i)})  DI = {score:.3f}"
        )
        ax.set_box_aspect(1)
        info[name] = {"DI": score, "majority_neighbor_counts": counts}
    return (
        fig,
        "按数据难度指数 DI 递增排列。每个少数类点取自身以外的五个近邻，统计多数类比例后等权平均。",
        {"m": 5, "order": list(info), "scenarios": info},
    )


def plot_chre_samples(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw actual retained samples and generated points, one panel per method."""
    data = validate(frame, "method role x# y#")
    groups = point_blocks(data)
    require(len(groups) <= 26, "Use <=26 panels")
    fig, axes = panels(len(groups), 3, (3.1, 2.61), look)
    stats = {}
    for j, (name, block) in enumerate(groups):
        ax = axes[j]
        for i, key in enumerate(("majority", "minority", "synthetic")):
            sub = block[block.role == key]
            if sub.empty:
                continue
            override = look.spec["roles"].get(key, {})
            shape = ("o", "^" if look.spec["palette"] == "mono" else "o", "*")[i]
            ax.scatter(
                sub.x,
                sub.y,
                marker=override.get("marker", shape),
                c=override.get("color", look.color(i)),
                s=(6 if i < 2 else 15) * (look.spec["marker_size"] / 4) ** 2,
                edgecolors="#2b2b2b",
                linewidths=0.18,
                label=key,
            )
        ax.set(xlim=limits(data.x), ylim=limits(data.y), xlabel=f"({chr(97 + j)})  {name}")
        ax.tick_params(labelsize="x-small", length=2)
        legend(ax, loc="upper right", fontsize="small", framealpha=0.77)
        stats[name] = block.role.value_counts().to_dict()
    return (
        fig,
        "各面板展示同一训练集在不同重采样方法下的原始保留点和合成点，坐标范围一致；删除点不重复绘制。",
        stats,
    )
