"""Federated long-tail dynamics and local/global distribution panels."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, validate, unit
from .grab_statistics import PID, method_grid, provenance
from .layout import legend
from .panels import complete, frame_axes, integers, ordered, stroke
from .style import Look


def plot_grab_gradients(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep single-client traces separate from a cross-client standard deviation."""
    band, pid = kind == "grab_clients", kind == "grab_pid"
    d = validate(
        frame, "method iteration# delta# basis" + (" sd#" if band else ""), "method iteration"
    )
    if band:
        require((d.sd >= 0).all(), "Invalid standard deviation")
        basis, note = provenance(d, "population", "sample")
    else:
        basis, note = provenance(d)
    require((d.iteration >= 0).all(), "Negative iteration")
    if basis != "digitized":
        integers(d.iteration)
    methods = method_grid(d, kind, "iteration", sparse=basis == "digitized")
    fig, axes = plt.subplots(
        5 if pid else 1,
        1,
        figsize=(5.7, 4.65) if pid else (5.25, 3.16),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        frame_axes(ax, look)
        ax.axhline(0, lw=0.52, ls=":" if pid else "-", color=look.spec["ink"], zorder=1)
        ax.margins(x=0, y=0.06)
    details = {}
    for i, m in enumerate(methods):
        ax = axes[i if pid else 0, 0]
        rows = d[d.method == m].sort_values("iteration")
        x, y = rows.iteration.to_numpy(float), rows.delta.to_numpy(float)
        opts = stroke(look, i, m, marker="")
        if band:
            sd = rows.sd.to_numpy(float)
            ax.fill_between(
                x,
                y - sd,
                y + sd,
                color=opts["color"],
                alpha=0.28 if look.source_colors(kind) else look.spec["band_alpha"],
                lw=0,
            )
        ax.plot(x, y, lw=look.spec["line_width"] * (0.56 if pid or band else 0.93), **opts, label=m)
        details[m] = {"points": len(rows), "support": [float(x[0]), float(x[-1])]}
        if pid:
            ax.set_ylabel(PID[m], rotation=0, labelpad=6, ha="right", va="center", fontsize="small")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True, prune="both"))
            ax.tick_params(axis="y", labelsize="x-small")
    axes[-1, 0].set_xlabel("Iterations")
    if pid:
        fig.supylabel("Gradient difference", fontsize="medium")
        note += "从上至下是基准和四组比例、积分、微分参数；同一量程，不把路径顶点平均作时间平均。"
    else:
        legend(fig, look, ncol=len(methods), fontsize="small")
        ax.set_ylabel("Mean gradient difference" if band else "Gradient difference")
        note += "差值按目标项贡献幅值减去非目标项贡献幅值累积。"
        if band:
            desc = {
                "population": "总体标准差",
                "sample": "样本标准差",
                "digitized": "标准差，原文未说明分母",
            }[basis]
            note += f"阴影为跨客户端正负一个{desc}，不是种子置信区间。"
    return fig, note, {"basis": basis, "traces": details}


def plot_grab_prior(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show distance and true-tail recall without assuming identical curve endpoints."""
    d = validate(frame, "ratio# round# metric value# basis", "ratio round metric")
    basis, note = provenance(d, "probability")
    integers(d["round"])
    ratios = sorted(float(x) for x in d.ratio.unique())
    require(len(ratios) == 3 and min(ratios) >= 1, "Use three imbalance ratios")
    require(set(d.metric) == {"distance", "recall"}, "Need distance and recall")
    lengths = d.groupby(["ratio", "metric"]).size()
    require(len(lengths) == 6 and lengths.min() >= 2, "Missing ratio or measurement")
    distance = d.loc[d.metric == "distance", "value"]
    unit(d.loc[d.metric == "recall", "value"])
    require((distance >= 0).all(), "Negative distance")
    if basis == "probability":
        require(
            (distance <= np.sqrt(2) + 1e-12).all(), "Invalid distance between probability vectors"
        )
        complete(d, "ratio round metric")
    fig, left = plt.subplots(figsize=(5.62, 3.58), layout="constrained")
    right = left.twinx()
    right.spines["right"].set_visible(True)
    frame_axes(left, look, grid=True)
    handles, spans = [], []
    for i, r in enumerate(ratios):
        label = f"IF = {r:g}"
        opts = stroke(look, i, label, marker="")
        marker = "os^"[i] if look.spec["palette"] == "mono" else opts["marker"]
        handles.append(Line2D([], [], color=opts["color"], marker=marker, label=label))
        for col, ax, dash in [("distance", left, "-"), ("recall", right, "--")]:
            v = d[(d.ratio == r) & (d.metric == col)].sort_values("round")
            ax.plot(
                v["round"],
                v.value,
                lw=look.spec["line_width"] * 0.72,
                color=opts["color"],
                marker=marker,
                ms=3,
                markevery=max(len(v) // 10, 1),
                ls=dash,
            )
            spans.append(
                {
                    "ratio": r,
                    "metric": col,
                    "first": int(v["round"].min()),
                    "last": int(v["round"].max()),
                    "rows": len(v),
                }
            )
    handles.extend(
        Line2D([], [], color=look.spec["ink"], ls=s, label=n)
        for s, n in [("-", "Distance"), ("--", "Tail recall")]
    )
    legend(fig, look, handles=handles, ncol=3, fontsize="small", columnspacing=1.15)
    right.set(ylim=(0, 1.025), ylabel="Tail identification rate")
    left.set(
        xlabel="Rounds", ylabel="L2 distance", ylim=(0, max(0.05, float(distance.max()) * 1.06))
    )
    if basis == "digitized":
        left.set_xlim(0, max(200, int(d["round"].max())))
        note += "距离沿用原图未明确的尺度；不将缺失轮次延长到正文的训练轮数。"
    note += "实线读左轴，虚线读右轴。尾类识别率的分母是预先确定的真实尾类数。"
    return fig, note, {"basis": basis, "support": spans, "max_distance": float(distance.max())}


def plot_grab_matrix(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Align the sum strip and each matrix via a stable training-count permutation."""
    d = validate(frame, "dataset client# label# count#", "dataset client label")
    for name in ["client", "label", "count"]:
        integers(d[name])
    sets = ordered(d, "dataset")
    require(len(sets) == 2 and max(map(len, sets)) <= 24, "Use two short dataset names")
    panels = []
    for name in sets:
        part = d.loc[d.dataset == name]
        complete(part, "client label")
        a = (
            part.pivot(index="client", columns="label", values="count")
            .sort_index()
            .sort_index(axis=1)
        )
        require(
            2 <= len(a) <= 200 and 2 <= a.shape[1] <= 500, "Use 2-200 clients and 2-500 classes"
        )
        require((a.sum(axis=1) > 0).all(), "Empty client")
        order = a.sum(axis=0).sort_values(ascending=False, kind="stable").index
        panels.append(a.loc[:, order])
    fig, axes = plt.subplots(
        2, 2, figsize=(7.7, 3.8), height_ratios=(0.075, 1), layout="constrained"
    )
    cmap = (
        LinearSegmentedColormap.from_list("counts", look.colors)
        if look.source_colors(kind)
        else look.heatmap()
    )
    report = {}
    for i, (name, a) in enumerate(zip(sets, panels)):
        strip, ax = axes[:, i]
        totals = a.sum(axis=0).to_numpy()
        positions = np.arange(0, len(totals), max(1, int(np.ceil(len(totals) / 10))))
        rowpos = np.arange(0, len(a), max(1, int(np.ceil(len(a) / 6))))
        for panel, v in [(strip, totals[None, :]), (ax, a.to_numpy())]:
            panel.imshow(v, cmap=cmap, aspect="auto", interpolation="nearest", vmin=0, vmax=v.max())
            for spine in panel.spines.values():
                spine.set_visible(False)
        strip.set(xticks=[], yticks=[])
        strip.set_title(name, fontsize="small", pad=3)
        ax.set_xticks(positions, a.columns[positions])
        ax.set_yticks(rowpos, a.index[rowpos])
        ax.set(xlabel="Class", ylabel="Client")
        ax.tick_params(length=2, labelsize="x-small")
        report[name] = {
            "class_order": a.columns.tolist(),
            "clients": a.index.tolist(),
            "class_counts": totals.tolist(),
            "cell_max": int(a.max().max()),
            "empty_cells": int((a.to_numpy() == 0).sum()),
        }
    return (
        fig,
        (
            "按训练总量降序排列类别，横轴仍为原类号。上条为全局总量，下图为本地计数。"
            "每个条带与矩阵均从零到各自最大值，深色表示更多；跨面板不比较绝对深浅。"
        ),
        report,
    )
