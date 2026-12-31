"""Fed-GraB accuracy panels: fixed comparisons, classes and ablations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, validate, unit
from .grab_statistics import method_grid, provenance
from .layout import legend
from .panels import frame_axes, integers, stroke
from .style import Look


def _fixed(d: pd.DataFrame, column: str) -> float:
    """Check that one horizontal reference applies to all x coordinates."""
    unit(d[column])
    require(d[column].nunique() == 1, f"Changing reference {column}")
    return float(d[column].iloc[0])


def _accuracy(ax: plt.Axes, scores: pd.Series) -> None:
    """Ensure nearly flat traces have useful breathing room, without cropping points."""
    low, high = float(scores.min()), float(scores.max())
    pad = max((high - low) * 0.1, 0.01)
    ax.set_ylim(max(-0.002, low - pad), min(1.002, high + pad))
    ax.set_ylabel("Test accuracy")


def plot_grab_scope(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Contrast priors only at observed and matched communication rounds."""
    d = validate(frame, "method round# ratio# accuracy# basis", "method round")
    basis, note = provenance(d)
    unit(d.accuracy)
    integers(d["round"])
    require(d.ratio.nunique() == 1 and d.ratio.min() >= 1, "Use a single global imbalance ratio")
    methods = method_grid(d, kind, "round", sparse=basis == "digitized")
    paired = d.pivot(index="round", columns="method", values="accuracy").dropna()
    require(not paired.empty, "No matched round")
    last = int(paired.index.max())
    diff = float(paired.loc[last, "Global-SGB"] - paired.loc[last, "Local-SGB"])
    fig, ax = plt.subplots(figsize=(5.05, 3.1), layout="constrained")
    for i, m in enumerate(methods):
        part = d[d.method == m].sort_values("round")
        ax.plot(
            part["round"],
            part.accuracy,
            label=m,
            lw=look.spec["line_width"] * 0.7,
            **stroke(look, i, m, marker=""),
        )
    ratio = float(d.ratio.iloc[0])
    legend(
        fig, look, ncol=2, fontsize="small", title=f"Global IF = {ratio:g}", title_fontsize="small"
    )
    ax.set_xlabel("Rounds")
    ax.margins(x=0.01)
    _accuracy(ax, d.accuracy)
    note += "固定全局失衡比；仅在两种方法均有记录的最后一轮报告差值，不择优取轮次。"
    return (
        fig,
        note,
        {
            "basis": basis,
            "ratio": ratio,
            "paired_rounds": len(paired),
            "last_common_round": last,
            "global_minus_local": diff,
        },
    )


def plot_grab_class(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Separate local training exposure from class-conditional evaluation."""
    d = validate(frame, "label# count# baseline# proposed# basis", "label").sort_values("label")
    basis, note = provenance(d)
    integers(d.label)
    for key in ("baseline", "proposed"):
        unit(d[key])
    if basis == "measured":
        integers(d["count"])
    else:
        note += "柱高为矢量标记的近似读数，极短柱无法确认整数频数。"
    require(
        2 <= len(d) <= 24 and d["count"].min() >= 0 and d["count"].max() > 0,
        "Invalid label count or local mass",
    )
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(max(5.42, len(d) * 0.36), 3.25), layout="constrained")
    frame_axes(ax, look)
    other = ax.twinx()
    other.spines["right"].set_visible(True)
    ax.bar(x, d["count"], color=look.color(0), width=0.27)
    ax.set_xticks(x, d.label)
    ax.set(xlabel="Class", ylabel="Local training count", ylim=(0, d["count"].max() * 1.15))
    ax.tick_params(axis="y", labelcolor=look.color(0))
    for i, (key, label) in enumerate([("baseline", "Softmax"), ("proposed", "Ours")], 1):
        other.plot(
            x,
            d[key],
            label=label,
            ms=3.5,
            lw=look.spec["line_width"] * 0.75,
            **stroke(look, i, label, marker="o"),
        )
    other.set(ylabel="Class accuracy", ylim=(0, 1.025))
    legend(fig, look, ncol=2, fontsize="small")
    note += "左侧是本地训练计数；右侧两条曲线按真实类别分别计算正确率，横轴不按表现重排。"
    return (
        fig,
        note,
        {
            "basis": basis,
            "labels": d.label.tolist(),
            "class_differences": (d.proposed - d.baseline).tolist(),
        },
    )


def plot_grab_suffix(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep full-prior balancing distinct from a static interval covering all labels."""
    d = validate(frame, "first# last# accuracy# dpa# basis", "first").sort_values("first")
    basis, note = provenance(d)
    unit(d.accuracy)
    integers(d["first"])
    integers(d["last"])
    reference = _fixed(d, "dpa")
    require(
        2 <= len(d) <= 20
        and d["last"].eq(len(d) - 1).all()
        and np.array_equal(d["first"], np.arange(len(d))),
        "Incomplete zero-based suffix grid",
    )
    fig, ax = plt.subplots(figsize=(max(5.5, len(d) * 0.52), 3.2), layout="constrained")
    ax.axhline(reference, **stroke(look, 0, "DPA", marker="", line="--"), lw=0.98, label="DPA")
    opts = stroke(look, 1, "Partially mounted", marker="o")
    opts["linestyle"] = "none"
    ax.plot(d["first"], d.accuracy, **opts, ms=4.45, label="Partially mounted")
    ax.set_xticks(d["first"], [f"{i}-{len(d) - 1}" for i in range(len(d))])
    ax.tick_params(axis="x", labelsize="small")
    ax.set_xlabel("Mounting strategy")
    _accuracy(ax, pd.concat([d.accuracy, d.dpa]))
    legend(fig, look, ncol=2, fontsize="small")
    note += "每个点为固定类别顺序的一个连续后缀；虚线是独立的 DPA 配置。区间不是独立重复。"
    return (
        fig,
        note,
        {"basis": basis, "dpa": reference, "dpa_minus_suffix": (reference - d.accuracy).tolist()},
    )


def plot_grab_target(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Respect signed, irregularly spaced settings and a single baseline."""
    d = validate(frame, "target# accuracy# fedavg# basis", "target").sort_values("target")
    basis, note = provenance(d)
    unit(d.accuracy)
    reference = _fixed(d, "fedavg")
    require(
        d.target.min() < 0 < d.target.max() and d.target.eq(0).any(), "Include zero and both signs"
    )
    fig, ax = plt.subplots(figsize=(5.15, 3.15), layout="constrained")
    ax.axvline(0, lw=0.65, color=look.spec["ink"], zorder=0)
    ax.axhline(reference, **stroke(look, 1, "FedAvg", line=":", marker=""), lw=1, label="FedAvg")
    ax.plot(
        d.target,
        d.accuracy,
        label="Fed-GraB",
        **stroke(look, 0, "Fed-GraB", marker="o"),
        ms=4,
        lw=1.09,
    )
    legend(fig, look, ncol=2, fontsize="small")
    _accuracy(ax, pd.concat([d.accuracy, d.fedavg]))
    ax.set_xlabel("Fixed target z(t)")
    note += "图 6(a) 标注与正文不一致，按正文把横轴解释为固定控制目标。水平线不是另一组逐目标观测。"
    return (
        fig,
        note,
        {
            "basis": basis,
            "fedavg": reference,
            "targets": d.target.tolist(),
            "accuracy_range": float(d.accuracy.max() - d.accuracy.min()),
        },
    )


def plot_grab_sweep(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare three methods on the same numerical imbalance-ratio grid."""
    d = validate(frame, "method ratio# accuracy# basis", "method ratio").sort_values("ratio")
    basis, note = provenance(d)
    unit(d.accuracy)
    require(d.ratio.min() >= 1, "Invalid imbalance ratio")
    methods = method_grid(d, kind, "ratio")
    fig, ax = plt.subplots(figsize=(5.22, 3.15), layout="constrained")
    for i, m in enumerate(methods):
        part = d.loc[d.method == m]
        ax.plot(
            part.ratio,
            part.accuracy,
            label=m,
            lw=look.spec["line_width"] * 0.69,
            **stroke(look, i, m, marker="os^"[i]),
            ms=3.4,
        )
    legend(fig, look, ncol=3, fontsize="small")
    _accuracy(ax, d.accuracy)
    ax.set_xlabel("Global imbalance factor")
    note += "相同失衡比下比较，点为实际横坐标，线仅引导阅读；不把相邻档位插值作新观测。"
    return fig, note, {"basis": basis, "ratios": sorted(d.ratio.unique().tolist())}
