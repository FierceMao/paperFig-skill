"""Huet et al. (KDD 2022): event timelines and a centered affiliation zone."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd

from .data import require, validate
from .event_ranges import continuous, intervals
from .panels import frame_axes, integers
from .style import Look


def timeline_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep three distinct event tracks and verify a declared low-value rule."""
    d = validate(
        frame, "step# value# truth# trivial# prediction# threshold# zoom_start# zoom_stop#", "step"
    )
    d = continuous(d, "truth", "trivial", "prediction")
    for key in ("threshold", "zoom_start", "zoom_stop"):
        require(d[key].nunique() == 1, f"Use a fixed {key} for one time series")
    integers(d.zoom_start)
    integers(d.zoom_stop)
    start, stop = int(d.zoom_start.iloc[0]), int(d.zoom_stop.iloc[0])
    left, right = int(d.step.min()), int(d.step.max()) + 1
    require(
        left <= start < stop <= right and 2 <= stop - start < right - left,
        "Use a proper half-open zoom window",
    )
    require(
        (d.trivial == (d.value < d.threshold)).all(), "Trivial track must equal value < threshold"
    )
    require(d.trivial.any() and d.prediction.any(), "Both tracks need detections")
    require(
        ((d.step >= start) & (d.step < stop) & (d.trivial == 1)).any(),
        "The zoom window must include part of the low-value event",
    )
    tracks = {
        key: (intervals(d[key].to_numpy()) + left).tolist()
        for key in ("truth", "trivial", "prediction")
    }
    return d, {
        "window": [left, right],
        "zoom": [start, stop],
        "threshold": float(d.threshold.iloc[0]),
        "tracks": tracks,
        "coordinates": "half-open",
        "unmarked_outside_trivial": int(((d.trivial == 0) & (d.prediction == 0)).sum()),
    }


def plot_event_timeline(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Connect the raw signal, full binary tracks and the same tracks under magnification."""
    d, stats = timeline_summary(frame)
    fig, (signal, whole, zoom) = plt.subplots(
        3, 1, figsize=(6, 4.3), layout="constrained", gridspec_kw={"height_ratios": [1.15, 1, 1.07]}
    )
    a, b = stats["zoom"]
    signal.plot(d.step, d.value, color=look.spec["ink"], lw=0.62 * look.spec["line_width"])
    signal.axhline(stats["threshold"], color=look.color(2), ls=":", lw=1.05)
    signal.set(xlim=stats["window"], ylabel="Value")
    whole.tick_params(axis="x", bottom=False, labelbottom=False)
    signal.grid(look.spec["grid"])
    for ax, (lo, hi) in zip((whole, zoom), (stats["window"], stats["zoom"])):
        for i, (key, runs) in enumerate(stats["tracks"].items()):
            segments = [(max(lo, x), min(hi, y) - max(lo, x)) for x, y in runs if x < hi and y > lo]
            ax.broken_barh(
                segments,
                (2 - i - 0.38, 0.76),
                facecolors=look.color(i),
                edgecolors=look.spec["ink"],
                lw=0.68,
                hatch=(None, "/", "..")[i] if look.spec["palette"] == "mono" else None,
            )
        ax.set(
            xlim=(lo, hi),
            ylim=(-0.57, 2.57),
            yticks=[2, 1, 0],
            yticklabels=["Truth", "Rule", "Predicted"],
        )
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(look.spec["grid"], axis="x")
    whole.axvspan(a, b, facecolor=look.spec["muted"], alpha=0.21, zorder=0)
    for x in (a, b):
        fig.add_artist(
            ConnectionPatch(
                (x, -0.48),
                (x, 2.52),
                "data",
                "data",
                axesA=whole,
                axesB=zoom,
                color=look.spec["muted"],
                lw=0.66,
                alpha=0.68,
            )
        )
    zoom.set_xlabel("Time step")
    return (
        fig,
        (
            f"上为原始序列，虚线表示数值低于 {stats['threshold']:g} 的简单规则。中、下分别显示全程及"
            f" [{a}, {b}) 内的真实事件、规则命中和已提供的预测。"
            "每个矩形按左闭右开时间区间定位，未根据标签修改预测。"
            "局部密集片段可改变按事件平均的结果，不能由此推断整体定位准确。"
        ),
        stats,
    )


def zone_scores(frame: pd.DataFrame) -> dict:
    """Use the single-point limit of the recall survival integral in Eq. 11."""
    data = validate(frame, "proportion#", "proportion").sort_values("proportion")
    p = data.proportion.to_numpy(float)
    require(
        len(p) >= 5 and (p > 0).all() and (p < 1).all(),
        "Use at least five distinct proportions strictly between zero and one",
    )
    require(
        np.isclose(p, 0.2, rtol=0, atol=1e-12).any(),
        "Include the reference width 0.2 for the top panel",
    )
    # The printed coefficient 16/9 in Eq. 25 disagrees with both Eq. 11 and Fig. 4.
    # Integrating the clipped distance on the far side gives 9/16, not 16/9.
    recall = {
        "a": p / 4,
        "b": (1 - p) / 2 + 25 / (64 * p) * np.maximum(0, p - 1 / 5) ** 2,
        "c": 1 - p + 9 / (16 * p) * np.maximum(0, p - 1 / 3) ** 2,
        "d": 1 - p / 2 + 1 / (2 * p) * np.maximum(0, p - 1 / 2) ** 2,
    }
    precision = {
        "a": np.zeros_like(p),
        "b": (1 - p) / 2,
        "c": np.ones_like(p),
        "d": np.ones_like(p),
    }
    return {
        "proportion": p.tolist(),
        "reference_width": 0.2,
        "zone": [0, 1],
        "reference_points": {"a": 0.0, "b": 0.2, "c": 0.4, "d": 0.5},
        "precision": {k: v.tolist() for k, v in precision.items()},
        "recall": {k: v.tolist() for k, v in recall.items()},
        "source_conflict": {
            "equation": 25,
            "printed": "16/9",
            "integral_and_figure": "9/16",
            "printed_c": (1 - p + 16 / (9 * p) * np.maximum(0, p - 1 / 3) ** 2).tolist(),
        },
    }


def plot_zone_scores(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare positions a-d with a shared centered ground-truth segment."""
    stats = zone_scores(frame)
    fig = plt.figure(figsize=(5.5, 3.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[0.59, 1])
    top = fig.add_subplot(grid[0, :])
    top.broken_barh(
        [(0.4, 0.2)], (0.72, 0.56), facecolors=look.color(4), edgecolors=look.spec["ink"], lw=0.75
    )
    top.text(0.62, 1, "p = 1/5", va="center", fontsize="small")
    for x in (0, 1):
        top.axvline(x, color=look.spec["ink"], ls="--", lw=0.7)
    for i, (k, x) in enumerate(stats["reference_points"].items()):
        top.text(
            x,
            0,
            k,
            va="center",
            ha="center",
            weight="bold",
            color="black" if i < 2 and look.source_colors(kind) else look.spec["ink"],
            bbox={"boxstyle": "round,pad=.18", "fc": look.color(i), "ec": "none", "alpha": 0.52},
        )
    top.set(
        xlim=(-0.05, 1.05),
        ylim=(-0.38, 1.45),
        yticks=[1, 0],
        yticklabels=["Truth", "Point"],
        xlabel="Time (HH:MM)",
        xticks=np.linspace(0, 1, 6),
        xticklabels=["00:00", "00:12", "00:24", "00:36", "00:48", "01:00"],
    )
    frame_axes(top, look, True)
    for i, key in enumerate(("precision", "recall")):
        ax = fig.add_subplot(grid[1, i])
        frame_axes(ax, look, True)
        ax.axvline(0.2, color=look.color(4), lw=1)
        for j, (label, values) in enumerate(stats[key].items()):
            ls = ("-", "--", "-.", ":")[j] if look.spec["palette"] == "mono" else "-"
            ax.plot(stats["proportion"], values, color=look.color(j), ls=ls, lw=1.22)
        for label, x, y in (
            [("a", 0.12, 0.10), ("b", 0.15, 0.55), ("c, d", 0.76, 0.9)]
            if not i
            else [("a", 0.17, 0.13), ("b", 0.16, 0.51), ("c", 0.54, 0.6), ("d", 0.84, 0.76)]
        ):
            ax.text(x, y, label, ha="center", va="center", fontsize="small")
        ax.set(
            xlim=(-0.02, 1.02), ylim=(-0.04, 1.04), xticks=[0, 0.2, 0.5, 1], ylabel=key.capitalize()
        )
    fig.supxlabel("Proportion p occupied by the centered event", fontsize=look.spec["font_size"])
    return (
        fig,
        (
            "以居中事件占比 p 为横轴，比较单点落在区域边界、边界与事件间的中点、事件起点和中心"
            "（a 至 d）的 affiliation 精确率与召回率。上图取 p=1/5。"
            "位置 c 按式（11）积分，与图 4 一致；式（25）印为 16/9，而积分给出 9/16。"
            "两种读法均记入审计。仅适用于单点极限与居中事件，不是任意预测的通用评分器。"
        ),
        stats,
    )
