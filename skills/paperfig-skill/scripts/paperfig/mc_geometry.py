"""MC-CCR geometry: Euclidean cross sections, realized translations and snapshots."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .data import require, validate
from .panels import panels
from .style import Look

SAMPLERS = ("Original", "S-SMOTE", "Borderline S-SMOTE", "S-SMOTE + ENN", "MC-CCR")
CLASSES = ("large_a", "target", "large_b", "small_a", "small_b")
LABELS = ("majority", "minor_a", "minor_b", "mislabeled")
GENERATED = ("generated_a", "generated_b")


def _square(axes, coords: np.ndarray, look: Look, *, unit_window: bool = True) -> list[float]:
    """Give all stages of a process the same unlabeled, equal-unit window."""
    require(np.isfinite(coords).all(), "Invalid coordinates")
    if unit_window and coords.min() >= 0 and coords.max() <= 1:
        low, high = np.zeros(2), np.ones(2)
    else:
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        center = (hi + lo) / 2
        width = (hi - lo).max()
        require(width > 0, "All points coincide")
        low, high = center - 0.56 * width, center + 0.56 * width
    for ax in axes:
        ax.set(
            xticks=[],
            yticks=[],
            facecolor="#EEEEEE",
            aspect="equal",
            xlim=(low[0], high[0]),
            ylim=(low[1], high[1]),
        )
        for spine in ax.spines.values():
            spine.set_linewidth(0.56)
            spine.set_color(look.spec["ink"])
    return [*low.tolist(), *high.tolist()]


def _scatter(
    ax: plt.Axes,
    xy: np.ndarray,
    key: str,
    index: int,
    look: Look,
    *,
    edge: bool = False,
    faded: bool = False,
    size: float = 1.0,
) -> None:
    """Retain class color across stages; a dark outline encodes generated rows."""
    spec = look.spec["series"].get(key, {})
    color = "#BFBFBF" if faded else spec.get("color", look.color(index))
    marker = spec.get(
        "marker",
        ("o", "s", "^", "D", "v", "p")[index % 6] if look.spec["palette"] == "mono" else "o",
    )
    kwargs = {} if marker in {"+", "x"} else {"edgecolor": look.spec["ink"] if edge else "#F2F2F2"}
    ax.scatter(
        *xy.T,
        c=[color],
        s=look.spec["marker_size"] ** 2 * size,
        marker=marker,
        linewidth=0.52 if edge else 0.34,
        alpha=0.93,
        zorder=4 if edge else 3,
        **kwargs,
    )


def translate(major: np.ndarray, seeds: np.ndarray, radii: np.ndarray) -> tuple:
    """Accumulate all translations at the original locations (Algorithm 1).

    One seed at a time avoids the full seeds-by-majority distance matrix.
    The final radius is supplied, not estimated by the illustration.
    """
    require(
        major.ndim == seeds.ndim == 2
        and major.shape[1] == seeds.shape[1] == 2
        and len(major) > 0
        and len(seeds) > 0,
        "Expected nonempty two-dimensional arrays",
    )
    require(
        radii.shape == (len(seeds),) and (radii > 0).all() and np.isfinite(radii).all(),
        "Each seed needs a positive finite radius",
    )
    delta = np.zeros_like(major, dtype=float)
    energies = []
    for seed, radius in zip(seeds, radii):
        v = major - seed
        d = np.linalg.norm(v, axis=1)
        require(
            np.isfinite(d).all() and (d > 0).all(),
            "Coincident center and majority point: direction undefined",
        )
        margin = np.maximum(0, radius - d)
        delta += v * (margin / d)[:, None]
        energies.append(float(radius + margin.sum()))
    return major + delta, energies


def _sphere_data(frame: pd.DataFrame, single: bool) -> tuple:
    d = validate(frame, "id role x# y# radius#", "id")
    roles = {"majority", "minority"} if single else {"majority", "minority", "synthetic"}
    require(set(d.role) == roles, "Missing or extra role")
    require(d.radius[d.role != "minority"].eq(0).all(), "Only minority seeds have radii")
    a, b, z = [
        d.loc[d.role == key, ["x", "y"]].to_numpy(float)
        for key in ("majority", "minority", "synthetic")
    ]
    require(len(a) > len(b) and (not single or len(b) == 1), "Wrong seed or majority count")
    r = d.radius[d.role == "minority"].to_numpy(float)
    moved, energies = translate(a, b, r)
    return a, b, z, r, moved, energies


def plot_orbits(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Build the expansion rings from the sorted distances inside the final disk."""
    a, b, _, r, moved, energy = _sphere_data(frame, True)
    seed, radius = b[0], r[0]
    distances = np.linalg.norm(a - seed, axis=1)
    inside = distances < radius
    radii = np.unique(np.r_[distances[inside], radius])[::-1]
    require(inside.any() and len(radii) <= 25, "Use 1–24 interior distance levels")
    fig, axes = panels(1, 1, (3.33, 3.33), look)
    ax = axes[0]
    _square(axes, np.vstack((a, b - radius, b + radius)), look, unit_window=False)
    ramp = [to_rgb(look.color(0)), 0.24 * np.array(to_rgb(look.color(0))) + 0.76]
    for i, (q, t) in enumerate(zip(radii, np.linspace(0, 1, len(radii)))):
        color = (
            look.color(i)
            if look.source_colors(kind) and len(radii) == 4
            else np.clip(np.dot([1 - t, t], ramp), 0, 1)
        )
        ax.add_patch(Circle(seed, q, fc=color, ec="none"))
    for xy, end in zip(a[inside], moved[inside]):
        ax.plot(*np.vstack((xy, end)).T, c=look.color(5), lw=1.26)
    _scatter(ax, b, "minority", 3, look, size=1.6)
    _scatter(ax, a, "majority", 4, look, size=1.6)
    _scatter(ax, moved[inside], "translated", 5, look, size=1.6)
    return (
        fig,
        (
            "单个少数类中心的欧氏截面。各内环对应首次触及多数类点的距离，最外圈为给定终止半径；"
            "线段从原位置连接到径向平移后的边界点。"
        ),
        {
            "ring_radii": radii.tolist(),
            "implied_energy": energy[0],
            "translated": moved.tolist(),
            "changed": int(inside.sum()),
        },
    )


def plot_binary(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show the actual seeds, disks, combined translations and generated samples."""
    a, b, z, r, moved, energies = _sphere_data(frame, False)
    worst = max(
        float((cdist(z[i : i + 512], b) - r).min(axis=1).max()) for i in range(0, len(z), 512)
    )
    require(worst <= 1e-8 * max(1.0, r.max()), "A generated point lies outside all Euclidean disks")
    fig, axes = panels(4, 4, (2.58, 2.58), look)
    window = _square(axes, np.vstack((a, b, z, moved)), look)
    for i, ax in enumerate(axes):
        if i:
            for seed, q in zip(b, r):
                ax.add_patch(Circle(seed, q, fc=look.color(0), ec="none", alpha=0.18))
        if i == 2:
            _scatter(ax, a, "majority", 1, look, faded=True)
            for start, end in zip(a, moved):
                if not np.allclose(start, end, rtol=0, atol=1e-10):
                    ax.plot(*np.stack((start, end)).T, c=look.color(1), lw=0.75)
        _scatter(ax, b, "minority", 0, look)
        _scatter(ax, moved if i >= 2 else a, "majority", 1, look)
        if i == 3:
            _scatter(ax, z, "minority", 0, look, edge=True)
    quota = (len(a) - len(b)) * (1 / r) / (1 / r).sum()
    return (
        fig,
        (
            "从左到右：原始分布、给定少数类作用球、按原位置累加平移、叠加实际生成点。"
            "浅灰点标出平移前位置，深描边标出合成点。这里只重算欧氏位移，不用期望配额补齐合成点。"
        ),
        {
            "seeds": len(b),
            "majority": len(a),
            "generated": len(z),
            "window": window,
            "implied_energy": energies,
            "translated": moved.tolist(),
            "shifted": int((np.linalg.norm(a - moved, axis=1) > 1e-9).sum()),
            "floor_count": int(np.floor(quota).sum()),
            "rounded_count": int(np.rint(quota).sum()),
        },
    )


def plot_decomposition(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Track the same five classes through one realized MC-CCR decomposition."""
    d = validate(frame, "id role x# y# selected# dx# dy#", "id")
    require(set(d.role) == set(CLASSES) | {"synthetic"}, "Use five input roles and synthetic")
    require(d.selected.isin([0, 1]).all(), "selected must be 0 or 1")
    large = d.role.isin(["large_a", "large_b"])
    chosen = d.selected.eq(1)
    require((~chosen | large).all(), "Only larger groups may enter the pooled comparator")
    require(d.loc[~chosen, ["dx", "dy"]].eq(0).all().all(), "An unselected point cannot move")
    original = d.role != "synthetic"
    active = large | (d.role == "target")
    subset = chosen | (d.role == "target")
    counts = d.role.value_counts()
    require(
        min(counts.large_a, counts.large_b) > counts.target > max(counts.small_a, counts.small_b),
        "Labels must reflect the stated class-size order",
    )
    quota = max(counts.large_a, counts.large_b) // 2
    require(
        (d.loc[chosen, "role"].value_counts().reindex(["large_a", "large_b"]) == quota).all(),
        "Use floor(maximum class size / 2) from each larger class",
    )
    xy = d[["x", "y"]].to_numpy(float)
    moved = xy + d[["dx", "dy"]].to_numpy(float)
    fig, axes = panels(6, 6, (1.98, 1.98), look)
    window = _square(axes, np.vstack((xy, moved)), look)
    stages = (original, active, subset, subset, subset | ~original, np.ones(len(d), dtype=bool))
    for j, (ax, mask) in enumerate(zip(axes, stages)):
        for i, name in enumerate((*CLASSES, "synthetic")):
            group = mask & (d.role == name)
            if not group.any():
                continue
            index = 0 if j in (3, 4) and name == "large_b" else 1 if name == "synthetic" else i
            _scatter(
                ax,
                (xy if j < 4 else moved)[group],
                CLASSES[index],
                index,
                look,
                edge=name == "synthetic",
            )
    return (
        fig,
        (
            "从左至右：原样本、暂时排除更小类别、等量抽取两个较大类、合并为二分类、"
            "应用已有位移并显示生成点、恢复各类别和未抽中对象。仅表示一个目标类的一次处理。"
        ),
        {
            "selected_per_large_class": int(quota),
            "input": int(original.sum()),
            "output": len(d),
            "counts": counts.to_dict(),
            "window": window,
            "moved": int(d[["dx", "dy"]].ne(0).any(axis=1).sum()),
        },
    )


def plot_comparison(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep original and overlaid points distinct without imputing hidden deletions."""
    d = validate(frame, "method id role x# y#", "method id")
    require(set(d.method) == set(SAMPLERS), "Expected five MC-CCR reference panels")
    ref_rows = d[d.method == "Original"].set_index("id")
    require(
        set(ref_rows.role) == set(LABELS),
        "Expected original majority, two minorities and flagged noise",
    )
    require(ref_rows.role.value_counts().idxmax() == "majority", "Invalid majority group")
    fig, axes = panels(5, 5, (2.29, 2.53), look)
    result = {}
    window = _square(axes, d[["x", "y"]].to_numpy(float), look)
    for j, (ax, name) in enumerate(zip(axes, SAMPLERS)):
        block = d[d.method == name].set_index("id")
        obs = block.loc[block.role.isin(LABELS)]
        require(
            set(block.role) <= set(LABELS + GENERATED) and set(obs.index) == set(ref_rows.index),
            "Use an identical background of original observations in all five panels",
        )
        obs = obs.reindex(ref_rows.index)
        require(
            obs.role.equals(ref_rows.role)
            and np.allclose(obs[["x", "y"]], ref_rows[["x", "y"]], rtol=0, atol=1e-8),
            "Original identities, coordinates and labels must match across panels",
        )
        if j:
            require(set(GENERATED) <= set(block.role), "Need both overlay groups")
        for i, role in enumerate(LABELS + GENERATED):
            group = block.loc[block.role == role, ["x", "y"]].to_numpy(float)
            if len(group):
                index = i if i < 4 else i - 3
                _scatter(ax, group, LABELS[index], index, look, edge=i >= 4, size=0.8)
        ax.set_xlabel(f"({chr(97 + j)}) {name}", fontsize="small")
        result[name] = block.role.value_counts().to_dict()
    return (
        fig,
        (
            "固定原始背景，比较五幅带噪多类分布；显式标记误标样本，深边为各方法的叠加层。"
            "图层并非逐行训练日志，不能由轮廓推断清洗时删除或保留的样本。"
        ),
        {"roles": result, "window": window},
    )
