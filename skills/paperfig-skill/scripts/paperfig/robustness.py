"""CHRE figures: paired dataset distributions and label-noise stress tests."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .data import require, unit, validate
from .panels import complete, frame_axes, legend, ordered, panels, stroke
from .style import LINES, Look

RATES = [0.0, 0.05, 0.10, 0.15, 0.20]


def plot_box(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show one mean per dataset, not individual dependent validation folds."""
    data = validate(frame, "dataset classifier method metric value#")
    complete(data, "dataset classifier method metric")
    unit(data.value)
    methods = ordered(data, "method")
    classifiers, metrics = ["SVM", "MLP", "KNN"], ["AUC", "F-measure"]
    require(
        set(data.classifier) == set(classifiers) and set(data.metric) == set(metrics),
        "Expected SVM/MLP/KNN and AUC/F-measure",
    )
    require(
        data.dataset.nunique() >= 3 and 2 <= len(methods) <= 24, "Need >=3 datasets, 2–24 methods"
    )
    fig, axes = panels(6, 3, (max(3.25, 0.24 * len(methods)), 2.61), look)
    info = {}
    for ax, (clf, metric) in zip(axes, [(c, m) for m in metrics for c in classifiers]):
        block = data[(data.metric == metric) & (data.classifier == clf)]
        samples = [block[block.method == m].value.to_numpy() for m in methods]
        body = ax.boxplot(
            samples,
            whis=1.5,
            patch_artist=True,
            widths=0.80,
            medianprops={"color": "#484848", "linewidth": 0.7},
            flierprops={
                "marker": "d",
                "markersize": 2.2,
                "markerfacecolor": "#666666",
                "markeredgewidth": 0,
            },
        )
        for i, box in enumerate(body["boxes"]):
            box.set(
                facecolor=stroke(look, i, methods[i])["color"], edgecolor="#484848", linewidth=0.6
            )
        for line in body["caps"] + body["whiskers"]:
            line.set(color="#484848", linewidth=0.67)
        ax.set_xticks(
            np.arange(1, len(methods) + 1), methods, rotation=45, ha="right", fontsize="small"
        )
        ax.set_title(f"{clf} {metric}", pad=2)
        ax.tick_params(length=2, pad=1)
        info[f"{clf} {metric}"] = {
            m: np.quantile(v, [0.25, 0.5, 0.75]).tolist() for m, v in zip(methods, samples)
        }
    return (
        fig,
        (
            f"在 {data.dataset.nunique()} 个数据集上分别汇总每个分类器和方法的 AUC 与 F-measure。"
            "箱体为四分位区间，中线为中位数，须延伸至 1.5 倍四分位距内的最远观测。"
        ),
        {"unit": "dataset mean", "whis": 1.5, "quartiles": info},
    )


def plot_noise_auc(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare test AUC at the five label-flip rates used in the study."""
    data = validate(frame, "dataset noise# method auc#")
    complete(data, "dataset method noise")
    unit(data.auc)
    require(sorted(data.noise.unique()) == RATES, "Expected noise 0, .05, .10, .15, .20")
    names, methods = ordered(data, "dataset"), ordered(data, "method")
    require(len(names) <= 26 and 2 <= len(methods) <= 16, "Use up to 26 datasets and 2–16 methods")
    fig, axes = panels(len(names), 5, (2.61, 2.42), look)
    stats = {}
    for j, (name, ax) in enumerate(zip(names, axes)):
        table = (
            data[data.dataset == name]
            .pivot(index="noise", columns="method", values="auc")
            .sort_index()
        )
        stats[name] = {m: table[m].tolist() for m in methods}
        for i, m in enumerate(methods):
            sty = stroke(look, i, m, marker=("", ".", "x", "+")[i // 4], line=LINES[i % 4])
            ax.plot(RATES, table[m], label=m, **sty, lw=look.spec["line_width"] * 0.77, ms=2.2)
        ax.tick_params(labelsize="small", pad=1, length=2)
        ax.set_xticks(RATES, [f"{v:.2f}" for v in RATES])
        ax.set_xlabel("The value of label noise level", fontsize="small", labelpad=1)
        legend(
            ax,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            frameon=False,
            ncol=4,
            columnspacing=0.5,
            fontsize=look.spec["font_size"] * 0.61,
        )
        ax.text(
            0.5,
            -0.53,
            f"({chr(97 + j)})  {name}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            style="italic",
        )
    return (
        fig,
        (
            "不同数据集上固定测试集的 AUC。横轴为训练集中多数类标签被翻为少数类的比例；"
            "各面板纵轴单独缩放，按刻度比较。"
        ),
        {"rates": RATES, "auc": stats},
    )


def plot_noise_kde(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Estimate contribution distributions from logged V and known flip status."""
    d = validate(frame, "dataset noise# group id v#", "dataset noise id")
    require(
        set(d.group) == {"Origin", "Noise"} and sorted(d.noise.unique()) == RATES[1:],
        "Use Origin and Noise at .05, .10, .15, .20",
    )
    names = ordered(d, "dataset")
    require(len(names) <= 26, "Use <=26 datasets")
    cols = min(5, len(names))
    rows = math.ceil(len(names) / cols)
    fig = plt.figure(figsize=(2.62 * cols, 2.55 * rows), layout="constrained")
    layout = fig.add_gridspec(rows, cols)
    stats = {}
    for j, name in enumerate(names):
        grid = layout[j].subgridspec(4, 1, hspace=0.04)
        dataset = d[d.dataset == name]
        lo, hi = min(-0.25, dataset.v.min() - 0.1), max(1.25, dataset.v.max() + 0.1)
        x = np.linspace(lo, hi, 256)
        stats[name] = {}
        for r, rate in enumerate(RATES[1:]):
            a = fig.add_subplot(grid[r])
            frame_axes(a, look)
            stats[name][str(rate)] = {}
            for i, label in enumerate(("Origin", "Noise")):
                sub = dataset[(dataset.noise == rate) & (dataset.group == label)].v.to_numpy(float)
                require(
                    len(sub) >= 2 and np.ptp(sub) > 0, f"Need varied V in {name}, {rate}, {label}"
                )
                kde = gaussian_kde(sub, bw_method="scott")
                y = kde(x)
                color = stroke(look, i, label)["color"]
                a.fill_between(x, y, 0, fc=color, alpha=0.27)
                a.plot(x, y, color=color, lw=0.71, label=f"{label}:{sub.mean():.2f}")
                stats[name][str(rate)][label] = {
                    "n": len(sub),
                    "mean": float(sub.mean()),
                    "factor": float(kde.factor),
                }
            a.set(xlim=(lo, hi), yticks=[])
            a.set_ylim(bottom=0)
            a.tick_params(length=1.4, pad=1, labelsize="x-small", labelbottom=r == 3)
            legend(
                a,
                loc="upper right",
                fontsize=look.spec["font_size"] * 0.6,
                handlelength=1.25,
                borderaxespad=0.12,
                borderpad=0.12,
                frameon=False,
                labelspacing=0.1,
            )
            if r == 3:
                a.set_xlabel(f"({chr(97 + j)})  {name}", fontstyle="italic", labelpad=2)
    return (
        fig,
        (
            "每个数据集自上而下对应 5%、10%、15%、20% 训练标签噪声。"
            "原少数类和翻转样本的贡献值 V 分组估计高斯核密度，图例给出组均值。"
        ),
        {"bandwidth": "Scott", "levels": RATES[1:], "groups": stats},
    )
