"""Cost curves, PR gain, skew stress tests and minority-only potential."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.metrics import roc_curve

from .data import require, unit, validate
from .diagnostics import count_curve
from .panels import complete, constant, legend, limits, ordered, panels, stroke
from .resampling import potential
from .style import Look


def cost_points(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute PCF(+) and expected cost relative to the all-errors cost."""
    d = validate(frame, "dataset method prior# cost_fn# cost_fp# fnr# fpr#")
    unit(d.fnr)
    unit(d.fpr)
    require(
        d.prior.between(0, 1, inclusive="neither").all(), "Require an interior positive prevalence"
    )
    require(
        d.cost_fn.gt(0).all() and d.cost_fp.gt(0).all(), "Misclassification costs must be positive"
    )
    fn_mass, fp_mass = d.prior * d.cost_fn, (1 - d.prior) * d.cost_fp
    d["pcf"] = fn_mass / (fn_mass + fp_mass)
    d["normalized"] = d.pcf * d.fnr + (1 - d.pcf) * d.fpr
    require(np.isfinite(d[["pcf", "normalized"]]).all().all(), "Cost scale overflow")
    constant(d, "dataset", "prior")
    for _, block in d.groupby("dataset"):
        complete(block, "method pcf")
        require(block.pcf.nunique() >= 2, "At least two paired cost ratios required")
    return d


def plot_cost_curves(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot observed cost-specific classifiers against the trivial triangular bound."""
    d = cost_points(frame)
    methods = ordered(d, "method")
    panels_by_dataset = list(d.groupby("dataset", sort=False))
    require(len(panels_by_dataset) <= 26, "Use up to 26 datasets")
    fig, axes = panels(len(panels_by_dataset), 3, (3.37, 2.85), look)
    stats = {}
    for j, (ax, (dataset, block)) in enumerate(zip(axes, panels_by_dataset)):
        ax.plot([0, 0.5, 1], [0, 0.5, 0], ":", color=look.color(0), lw=0.86, zorder=0)
        stats[dataset] = {}
        require(set(block.method) == set(methods), "Methods must match across datasets")
        for i, m in enumerate(methods):
            g = block[block.method == m].sort_values("pcf")
            style = stroke(look, i, m, marker=("", "*", "o", "+", "x", "s", "^")[i % 7])
            ax.plot(
                g.pcf, g.normalized, **style, label=m, lw=look.spec["line_width"] * 0.58, ms=2.75
            )
            stats[dataset][m] = g[["pcf", "normalized"]].to_dict("records")
        ax.set(
            xlim=(0, 1),
            ylim=(0, max(0.51, d.normalized.max() * 1.04)),
            xlabel=f"PCF(+)\n({chr(97 + j)}) {dataset}",
            ylabel="Normalized expected cost",
        )
        ax.tick_params(direction="in", top=True, right=True, labelsize="x-small")
        legend(ax, loc="upper right", fontsize="xx-small")
    return (
        fig,
        (
            "按正类先验与两类误判代价计算 PCF(+)；归一化成本为该权重乘 FNR 加剩余权重乘 FPR。"
            "三角折线为两个恒定分类器的较低成本，实际点来自不同代价设定。"
        ),
        stats,
    )


def _upper_chain(x: np.ndarray, y: np.ndarray) -> list[int]:
    """Find the upper ROC hull, keeping only its corner thresholds."""
    vertices = []
    for i in range(len(x)):
        if i + 1 < len(x) and x[i + 1] == x[i]:
            continue
        while len(vertices) >= 2:
            a, b = vertices[-2:]
            if (x[b] - x[a]) * (y[i] - y[b]) < (y[b] - y[a]) * (x[i] - x[b]) - 1e-14:
                break
            vertices.pop()
        vertices.append(i)
    return vertices


def gain_segments(tp: np.ndarray, fp: np.ndarray, p: int, n: int) -> list:
    """Clip in count space before transforming; do not join disjoint visible segments."""
    edges = []
    prior = p / (p + n)
    for i in range(len(tp) - 1):
        a, b = np.array([tp[i], fp[i]], float), np.array([tp[i + 1], fp[i + 1]], float)
        lo, hi = 0.0, 1.0
        # Recall >= prevalence and precision >= prevalence are linear halfspaces here.
        for u, v in (
            (a[0] - prior * p, b[0] - prior * p),
            (n * a[0] - p * a[1], n * b[0] - p * b[1]),
        ):
            if u < 0 and v < 0:
                hi = -1.0
                break
            if u < 0:
                lo = max(lo, -u / (v - u))
            elif v < 0:
                hi = min(hi, -u / (v - u))
        if lo > hi:
            continue
        pair = []
        for f in [lo, hi]:
            t, negative = a + f * (b - a)
            pair.append(
                np.clip([1 - (p / n) * (p - t) / t, 1 - (p / n) * negative / t], 0, 1).tolist()
            )
        edges.append(pair)
    return edges


def plot_pr_gain(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare PR and PRG with F1 isometrics and ROC-hull thresholds."""
    d = validate(frame, "id truth# score#", "id")
    require(set(d.truth) == {0, 1}, "Require binary ground truth with both classes")
    y, score = d.truth.to_numpy(int), d.score.to_numpy(float)
    p, n = int(y.sum()), int((1 - y).sum())
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    tp, fp = np.rint(tpr * p), np.rint(fpr * n)
    _, _, recall, precision = count_curve(y, score)
    vertices = _upper_chain(fp, tp)
    idx = np.asarray([k for k in vertices if tp[k] > 0], int)
    segments = gain_segments(tp, fp, p, n)
    hull = gain_segments(tp[vertices], fp[vertices], p, n)
    fig, (a, b) = panels(2, 2, (3.85, 3.8), look)
    for ax in (a, b):
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(11) / 10, yticks=np.arange(11) / 10)
        ax.set_box_aspect(1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot([0, 1], [0, 1], color=look.spec["ink"], lw=0.55)
        ax.tick_params(labelsize="small", length=2)
    a.set(xlabel="Recall", ylabel="Precision")
    b.set(xlabel="Recall Gain", ylabel="Precision Gain")
    prior = p / (p + n)
    for gain in (0, 0.25, 0.5, 0.75):
        target = prior / (1 - (1 - prior) * (1 + gain) / 2)
        r = np.linspace(target / (2 - target), 1, 301)
        style = {"color": look.spec["muted"], "lw": 0.63, "linestyle": "-" if gain == 0 else ":"}
        a.plot(r, target * r / (2 * r - target), **style)
        b.plot([gain, 1], [1, gain], **style)
    a.plot(recall, precision, color=look.color(0), lw=0.7, ls="--")
    a.scatter(
        tp[idx] / p,
        tp[idx] / (tp[idx] + fp[idx]),
        facecolors="none",
        edgecolors=look.color(1),
        s=20,
        lw=0.83,
        zorder=3,
    )
    b.add_collection(
        LineCollection(segments, colors=look.color(0), linestyles="--", linewidths=0.8)
    )
    b.add_collection(LineCollection(hull, colors=look.color(1), linestyles=":", linewidths=0.86))
    gx, gy = 1 - (p / n) * (p - tp[idx]) / tp[idx], 1 - (p / n) * fp[idx] / tp[idx]
    visible = (gx >= 0) & (gy >= 0)
    b.scatter(
        gx[visible],
        gy[visible],
        facecolors="none",
        edgecolors=look.color(1),
        s=20,
        lw=0.83,
        zorder=3,
    )
    return (
        fig,
        (
            "同一阈值路径的 PR 与 PR-Gain。空心点为 ROC 上凸包顶点的映射。"
            "右图仅显示非负增益，反对角线对应恒正预测的 F1，虚线为等 F1 线。"
        ),
        {
            "prevalence": prior,
            "roc_hull_indices": vertices,
            "gain_segments": segments,
            "gain_hull": hull,
            "omitted_negative_gain": True,
        },
    )


def plot_skew(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Match the five majority proportions and ten random-split means."""
    d = validate(frame, "method majority_share# repeat error#")
    complete(d, "method majority_share repeat")
    unit(d.error)
    levels = [0.9, 0.95, 0.98, 0.99, 0.995]
    require(
        sorted(d.majority_share.unique()) == levels and d.repeat.nunique() == 10,
        "Require 90%, 95%, 98%, 99%, 99.5% and 10 repetitions",
    )
    fig, (ax,) = panels(1, 1, (5.03, 2.74), look, True)
    info = {}
    for i, (name, block) in enumerate(d.groupby("method", sort=False)):
        stat = block.groupby("majority_share").error.agg(["mean", "std"]) * 100
        mean, sd = stat.to_numpy().T
        style = stroke(look, i, name, marker="", line=("-.", ":", "--", "--", "-", "-")[i % 6])
        ax.errorbar(
            range(5),
            mean,
            yerr=sd,
            label=name,
            **style,
            elinewidth=0.85,
            lw=look.spec["line_width"] * 1.3,
        )
        info[name] = {"mean_pct": mean.tolist(), "sample_sd_pct": sd.tolist()}
    ax.set_xticks(range(5), ["90%", "95%", "98%", "99%", "99.5%"])
    ax.set(xlabel="Proportion of the majority class", ylabel="Test error %")
    legend(ax, loc="upper left", fontsize="small")
    return (
        fig,
        "按多数类比例分组，各点为十次随机划分的平均测试错误百分比。原图未给误差棒定义，此处明确采用一次样本标准差。",
        info,
    )


def plot_potential(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use only minority kernels, not the signed mutual-class potential in RBU."""
    d = validate(frame, "id role x# y#", "id")
    require(set(d.role) == {"majority", "minority"}, "Need original points of both classes")
    minor = d.loc[d.role == "minority", ["x", "y"]].to_numpy(float)
    fig, axes = panels(4, 4, (2.37, 2.63), look)
    x, y = [np.linspace(*limits(d[col]), 145) for col in ["x", "y"]]
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    info = {}
    for i, (ax, gamma) in enumerate(zip(axes, [0.1, 0.25, 0.5, 1.0])):
        phi = potential(grid, minor, np.ones(len(minor), bool), gamma).reshape(len(y), len(x))
        require(phi.max() > phi.min(), "Constant potential; check coordinate scale")
        levels = np.linspace(phi.min(), phi.max(), 9)[1:-1]
        cmap = plt.get_cmap("viridis") if look.source_colors(kind) else look.heatmap()
        ax.contour(x, y, phi, levels=levels, cmap=cmap, linewidths=0.85)
        for j, role in enumerate(("majority", "minority")):
            points = d[d.role == role]
            spec = look.spec["roles"].get(role, {})
            ax.scatter(
                points.x,
                points.y,
                marker=spec.get("marker", "o"),
                s=look.spec["marker_size"] ** 2 * 0.49,
                color=spec.get("color", look.color(j)),
                edgecolors="white",
                lw=0.18,
            )
        ax.set(xticks=[], yticks=[], facecolor="#eeeeee", xlabel=f"({chr(97 + i)})  γ = {gamma}")
        info[str(gamma)] = {"levels": levels.tolist(), "maximum": float(phi.max())}
    return (
        fig,
        "固定原始训练点；等高线只对少数类径向核贡献求和。各面板 γ 依次为 0.1、0.25、0.5 和 1.0，等值级按本面板范围设置。",
        info,
    )
