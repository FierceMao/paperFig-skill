"""Item-popularity concentration and feature moments for imbalanced regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .data import require, validate
from .panels import complete, constant, integers, legend, ordered, panels
from .style import Look, lighten


def plot_popularity(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Locate rating-mass cut points on the descending item-frequency curve."""
    d = validate(frame, "dataset item ratings#", "dataset item")
    integers(d.ratings, 1)
    names = ordered(d, "dataset")
    fig, axes = panels(len(names), 2, (4.65, 2.94), look)
    stats = {"datasets": {}}
    for ax, name in zip(axes, names):
        table = d[d.dataset == name].sort_values(["ratings", "item"], ascending=[False, True])
        counts = table.ratings.to_numpy(dtype=float)
        cdf = counts.cumsum() / counts.sum()
        breaks = np.searchsorted(cdf, [0.5, 0.75]) + 1
        a, b = map(int, breaks)
        n = len(counts)
        ax.plot(np.arange(n + 1), np.r_[0, cdf], color=look.color(0), lw=0.95)
        for pos, y in zip((a, b), (0.5, 0.75)):
            ax.axhline(y, color=look.color(1), lw=0.64, ls=":")
            ax.text(
                0.985,
                y,
                f"{y:g}",
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
                color=look.color(1),
                bbox={"fc": "white", "ec": "none", "pad": 0.5},
            )
        for i, pos in enumerate(sorted(set((a, b)))):
            ax.axvline(pos, color=look.color(1), lw=0.65, ls=":")
            ax.text(
                pos,
                0.045 + 0.094 * i * (b - a < 0.15 * n),
                str(pos),
                ha="right" if pos > n * 0.86 else "left",
                va="bottom",
                color=look.color(1),
            )
        for label, left, right in (("Head", 0, a), ("Mid", a, b), ("Tail", b, n)):
            if left == right:
                continue
            xpos = (left + right) * 0.5
            y = np.interp(xpos, np.arange(n + 1), np.r_[0, cdf])
            dx = max(0.01, (right - left) / n)
            dy = cdf[right - 1] - (cdf[left - 1] if left else 0)
            angle = np.degrees(np.arctan(0.54 * dy / dx))
            ax.text(
                max(0.066 * n, min(0.944 * n, xpos)),
                max(0.265, y - 0.068),
                label,
                rotation=angle,
                va="center",
                ha="center",
            )
        ax.set(
            xlim=(0, n),
            ylim=(0, 1),
            yticks=np.linspace(0, 1, 11),
            xlabel=f"Item rank by decreasing popularity\n{name}",
            ylabel="Cumulative fraction of ratings",
        )
        stats["datasets"][name] = {
            "items": n,
            "ratings": int(counts.sum()),
            "rank_at_50_75": [a, b],
            "mass_at_cut": cdf[breaks - 1].tolist(),
            "group_sizes": [a, b - a, n - b],
            "cut_items": table.iloc[breaks - 1]["item"].tolist(),
            "ties_at_cut": [bool(pos < n and counts[pos - 1] == counts[pos]) for pos in (a, b)],
        }
    return (
        fig,
        (
            "按物品获得的评分条数降序绘制累计评分占比。竖线标记首次达到 50% 和 75% 评分量的物品名次，"
            "由此划分头部、中部和尾部。同一物品跨越两条线时中部为空。"
        ),
        stats,
    )


def _cosines(block: pd.DataFrame, field: str, ages: np.ndarray) -> np.ndarray:
    """Align feature coordinates and measure cosine against the 30-year bin."""
    table = block.pivot(index="age", columns="component", values=field).reindex(ages)
    values = table.to_numpy(dtype=float)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), f"Undefined cosine for {field}")
    vectors = values / norms
    return np.clip(vectors @ vectors[table.index.get_loc(30)], -1.0, 1.0)


def plot_feature_age(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compute separate similarities of feature mean and variance vectors."""
    d = validate(frame, "age# train_n# component mean# variance#")
    complete(d, "age component")
    constant(d, "age", "train_n")
    integers(d.age)
    integers(d.train_n, 2)
    require(
        d.age.le(100).all() and d.age.nunique() >= 3 and 30 in d.age.values,
        "Need observed age bins in 0–100 including age 30",
    )
    require(
        d.variance.ge(0).all() and d.component.nunique() >= 2,
        "Use at least two dimensions and nonnegative feature variances",
    )
    counts = d.groupby("age").train_n.first()
    ages = counts.index.to_numpy()
    groups = np.where(counts > 100, 0, np.where(counts >= 20, 1, 2))
    regions = ["Many-shot", "Medium-shot", "Few-shot"]
    fig, axes = panels(2, 1, (6.22, 2.13), look)
    stats = {
        "age": ages.tolist(),
        "anchor": 30,
        "train_n": counts.tolist(),
        "region": [regions[i] for i in groups],
    }
    colors = [lighten(look.color(i + 2), 0.73) for i in range(3)]
    for ax, field in zip(axes, ("mean", "variance")):
        values = _cosines(d, field, ages)
        stats[field + "_cosine"] = values.tolist()
        for age, group in zip(ages, groups):
            ax.axvspan(age - 0.5, age + 0.5, ec="none", fc=colors[group], zorder=0)
        ax.bar(ages, values, width=0.81, color=np.where(ages == 30, look.color(0), look.color(1)))
        lower = min(float(values.min()) - 0.052, 0.9)
        if lower < 0:
            ax.axhline(0, color=look.spec["ink"], lw=0.65)
        ax.set(
            ylabel=f"{field.title()} cosine similarity",
            ylim=(max(-1.02, lower), 1.035),
            xlim=(ages[0] - 0.5, ages[-1] + 0.5),
        )
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("Target value (Age)")
    labels = ["Anchor target (30)", "Other targets"] + [s + " region" for s in regions]
    legend(
        axes[0],
        handles=[
            Patch(fc=c, label=s) for c, s in zip([look.color(0), look.color(1)] + colors, labels)
        ],
        loc="upper right",
        fontsize="x-small",
    )
    return (
        fig,
        (
            "各年龄与 30 岁锚点的特征均值向量（上）及逐维方差向量（下）的余弦相似度。"
            "背景按训练样本数分为多样本（大于 100）、中样本（20 至 100）和少样本（低于 20），"
            "缺失年龄留白，纵轴按观测范围显示。"
        ),
        stats,
    )
