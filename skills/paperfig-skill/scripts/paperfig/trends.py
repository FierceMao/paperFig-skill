"""Paired trajectories over budgets, epochs or target imbalance ratios."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .data import grid, require, unit, validate
from .layout import legend
from .style import Look


def plot_trends(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw matched repeated curves with sample SD, or a parameter effect plot."""
    d = validate(frame, "series unit x# value#", "series unit x")
    unit(d.value)
    require(1 <= d.series.nunique() <= 8, "Use up to 8 series")
    require((d.x >= 0).all(), "Training counts and ratios cannot be negative")
    if kind == "sensitivity":
        require((d.x > 0).all() and bool(ref), "Use positive IR and supply --reference")
    else:
        require((d.x % 1 == 0).all(), "Expected integer counts")
    baseline = float(ref) if kind == "sensitivity" else None
    fig, axes = plt.subplots(
        2 if baseline is not None else 1,
        1,
        sharex=True,
        squeeze=False,
        height_ratios=[2, 1] if baseline is not None else [1],
        figsize=(5.1, 3.7 if baseline is not None else 2.95),
        layout="constrained",
    )
    ax = axes[0, 0]
    info = {}
    strokes = look.series(d.series.unique())
    for label, sub in d.groupby("series", sort=False):
        t = grid(sub, "unit", "x", "value").sort_index(axis=1)
        n = len(t)
        require(
            n == d.unit.nunique() and t.shape[1] == d.x.nunique() >= 2,
            "Series require the same units and x coordinates",
        )
        x = t.columns.to_numpy(dtype=float)
        avg = t.mean().to_numpy()
        sd = t.std().to_numpy() if n > 1 else None
        info[label] = {
            "x": x.tolist(),
            "mean": avg.tolist(),
            "sd": sd.tolist() if sd is not None else None,
        }
        style = dict(strokes[label], markevery=max(1, len(x) // 10))
        ax.plot(x, avg, label=label, **style)
        if sd is not None:
            ax.fill_between(
                x, avg - sd, avg + sd, alpha=look.spec["band_alpha"], color=style["color"], lw=0
            )
        if baseline is not None:
            require(baseline in t.columns, "Reference x must be observed")
            axes[1, 0].plot(x, (avg - t[baseline].mean()) * 100, **style)
    for a in axes.flat:
        a.grid(look.spec["grid"], axis="y")
    ax.set_ylabel("Score")
    if baseline is not None:
        axes[1, 0].axhline(0, ls=":", color=look.spec["ink"], lw=0.7)
        axes[1, 0].set_ylabel("Change (pp)")
        if len(x) <= 10:
            axes[1, 0].set_xticks(x)
    axes[-1, 0].set_xlabel(
        {
            "sensitivity": "Target imbalance ratio",
            "learning": "Epoch",
            "budget": "Training instances processed",
        }[kind]
    )
    legend(fig, look, *ax.get_legend_handles_labels(), ncols=min(4, d.series.nunique()))
    note = (
        f"同一组 {n} 个单位在各横坐标处的算术平均值，阴影为正负一个样本标准差。"
        if n > 1
        else "仅一个观测单位，未估计离散性。"
    )
    if baseline is not None:
        note += f"下图表示相对横坐标 {baseline:g} 的均值变化，单位为百分点。"
    return fig, note, info
