"""Separate discovery within a growing collection from coverage of fixed classes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, validate
from .lvis_inventory import class_lists
from .panels import panels, stroke
from .style import Look

SEED = 173
DRAWS = 10
GROUPS = ("rare", "common", "frequent")
MARKS = (5000, 20000)


def frequency_bins(count: np.ndarray) -> np.ndarray:
    """Classify distinct positive training images, including the endpoints 10 and 100."""
    return np.select([count == 0, count <= 10, count <= 100], [-1, 0, 1], default=2)


def checkpoints(total: int) -> list[int]:
    """Include the two v0.5 reference sizes exactly if available."""
    step = max(1, int(np.ceil(total / 120)))
    start = min(total, max(1, step))
    return sorted({*range(start, total, step), total, *(m for m in MARKS if m <= total)})


def growth_summary(frame: pd.DataFrame, *, frozen: bool) -> dict:
    """Sample images without replacement, counting distinct categories per draw."""
    d = validate(frame, "image classes", "image").sort_values("image")
    items = class_lists(d.classes)
    labels = sorted({key for row in items for key in row})
    require(len(items) >= 2 and len(labels) > 0, "Need multiple images and some positive labels")
    positions = {k: i for i, k in enumerate(labels)}
    lengths = np.array([len(row) for row in items])
    image_id = np.repeat(np.arange(len(items)), lengths)
    category = np.array([positions[k] for row in items for k in row], int)
    total_counts = np.bincount(category, minlength=len(labels))
    base = frequency_bins(total_counts)
    grid = checkpoints(len(items))
    rng = np.random.default_rng(SEED)
    sizes = np.zeros((DRAWS, len(grid)), int)
    groups = np.zeros((DRAWS, len(grid), 3), int)
    for trial in range(DRAWS):
        # Each object is assigned to its image's position in a random permutation.
        # Add counts once per image-class pair, never once per annotated instance.
        where = rng.permutation(len(items))[image_id]
        checkpoint = np.searchsorted(grid, where, side="right")
        counts = np.zeros_like(total_counts)
        order = np.argsort(checkpoint, kind="stable")
        ends = np.searchsorted(checkpoint[order], np.arange(len(grid)), side="right")
        start = 0
        for j, end in enumerate(ends):
            counts += np.bincount(category[order[start:end]], minlength=len(labels))
            start = end
            seen = counts > 0
            group = base if frozen else frequency_bins(counts)
            groups[trial, j] = np.bincount(group[seen], minlength=3)
            sizes[trial, j] = seen.sum()
    valid = (sizes > 0).all(axis=0)
    require(valid.sum() >= 2, "Fewer than two subset sizes have positive categories in every draw")
    pct = 100 * groups[:, valid, :] / sizes[:, valid, None]
    return {
        "grouping": "full_training" if frozen else "current_subset",
        "images": len(items),
        "classes": len(labels),
        "distinct_pairs": int(lengths.sum()),
        "empty_images": int(np.sum(lengths == 0)),
        "draws": DRAWS,
        "seed": SEED,
        "ddof": 1,
        "sizes": np.array(grid)[valid].tolist(),
        "excluded_sizes": np.array(grid)[~valid].tolist(),
        "discovered_mean": sizes[:, valid].mean(axis=0).tolist(),
        "discovered_sd": sizes[:, valid].std(axis=0, ddof=1).tolist(),
        "groups": {
            name: {
                "mean_pct": pct[:, :, i].mean(axis=0).tolist(),
                "sd_pct": pct[:, :, i].std(axis=0, ddof=1).tolist(),
                "full_count": int((base == i).sum()),
            }
            for i, name in enumerate(GROUPS)
        },
        "draw_counts": groups[:, valid, :].tolist(),
    }


def _label_mix(ax: plt.Axes, stats: dict, look: Look) -> None:
    """Place one label per group at the reference sizes; separate nearby values."""
    total = stats["images"]
    ax.set_xlim(0, 1.14 * total)
    last = -1.0
    for size in (*MARKS, total):
        if size not in stats["sizes"] or (size != total and size > total * 0.84):
            continue
        if size / total - last < 0.15:
            continue
        last = size / total
        idx = stats["sizes"].index(size)
        if size != total:
            ax.axvline(size, color=look.spec["muted"], ls=":", lw=0.9)
            ax.annotate(f"{size // 1000}k", (size, 102), ha="center", va="bottom", fontsize=7.5)
        values = [stats["groups"][key]["mean_pct"][idx] for key in GROUPS]
        order = np.argsort(values)
        offsets = np.arange(3) * 7.5
        ys = np.maximum.accumulate(np.sort(values) - offsets) + offsets
        ys -= max(0, ys[-1] - 99)
        for y, i in zip(ys, order):
            color = stroke(look, int(i), GROUPS[i])["color"]
            ax.annotate(
                f"{values[i]:.1f}%",
                (size, values[i]),
                xytext=(size + 0.012 * total, y),
                ha="left",
                va="center",
                fontsize=6.8,
                color=look.spec["ink"],
                arrowprops={
                    "arrowstyle": "-",
                    "color": color,
                    "lw": 0.6,
                    "shrinkA": 0,
                    "shrinkB": 0,
                }
                if abs(y - values[i]) > 1
                else None,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.83, "pad": 0.2},
            )


def plot_frequency_growth(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Recompute frequencies in Figure 9; hold training bins fixed in Figure 12."""
    frozen = kind == "subset_mix"
    stats = growth_summary(frame, frozen=frozen)
    n = 1 if frozen else 2
    fig, axes = panels(n, n, (5.65 if frozen else 3.92, 2.82), look, True)
    x = np.array(stats["sizes"])
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, stats["images"] * 1.035)
        ax.set_xlabel("Subset size (images)" if frozen else "Number of annotated images")
    if not frozen:
        mean = np.array(stats["discovered_mean"])
        sd = np.array(stats["discovered_sd"])
        axes[0].fill_between(
            x, mean - sd, mean + sd, color=look.color(0), alpha=look.spec["band_alpha"]
        )
        axes[0].plot(x, mean, **stroke(look, 0, "Observed", marker=""))
        axes[0].set_ylabel("Number of categories")
        axes[0].set_ylim(bottom=0)
    ax = axes[-1]
    for i, name in enumerate(GROUPS):
        values = stats["groups"][name]
        mean = np.array(values["mean_pct"])
        sd = np.array(values["sd_pct"])
        line = stroke(look, i, name, marker="")
        label = name if frozen else ("1-10 images (rare)", "11-100 (common)", ">100 (frequent)")[i]
        ax.plot(x, mean, label=label, **line)
        if frozen:
            ax.fill_between(
                x, mean - sd, mean + sd, color=line["color"], alpha=look.spec["band_alpha"]
            )
    ax.set_ylabel("Percent of categories")
    ax.set_ylim(-3, 103)
    if frozen:
        _label_mix(ax, stats, look)
    ax.legend(loc="best", fontsize=7.1, framealpha=0.93, frameon=True)
    grouping = (
        "按完整训练集一次分组。曲线表示不同大小的训练图像随机子集中，已出现的类别分别属于哪一组。"
        "5 千、2 万仅在范围内作规模参照，并非正式验证或测试得分。"
        if frozen
        else "左为累计发现的类别数，右为按当前子集图像数重新分组的类别比例；同一类别可随标注增加而换组。"
    )
    note = "若一次抽样没有任何正类，该规模不作图并记入审计。" if stats["excluded_sizes"] else ""
    return (
        fig,
        (
            grouping
            + "每类按含它的图像数划为 1 至 10、11 至 100 或超过 100，组比例分母为本次出现过的类别数。"
            "取 10 个随机不放回排列的前缀，先算每次比例再取均值，阴影为所示曲线的一个样本标准差"
            + ("。" if frozen else "（仅左图）。")
            + note
        ),
        stats,
    )
