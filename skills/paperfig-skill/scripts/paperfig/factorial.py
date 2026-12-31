"""Factorial experiments from LT-Soups, GraphSR, GraphSMOTE and EMCO."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .data import require, unit, validate
from .panels import complete, constant, frame_axes, integers, legend, ordered, panels, stroke
from .style import Look


def plot_long_tail(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Hold the head/tail class ratio apart from the training count ratio."""
    d = validate(frame, "rho# eta# method group accuracy#")
    complete(d, "rho eta method group")
    unit(d.accuracy)
    groups = ["All", "Head", "Tail"]
    rhos, etas = sorted(d.rho.unique().tolist()), sorted(d.eta.unique().tolist(), reverse=True)
    require(
        rhos == [50, 100, 250] and set(d.group) == set(groups), "Use ρ=50,100,250 and All/Head/Tail"
    )
    require(len(etas) == 11 and min(etas) > 0, "Use the 11 common positive head/tail ratios")
    methods = ordered(d, "method")
    require(2 <= len(methods) <= 8, "Use 2–8 methods")
    colors = [stroke(look, i, m)["color"] for i, m in enumerate(methods)]
    labels = [Patch(fc=c, ec=look.spec["ink"], lw=0.65, label=m) for c, m in zip(colors, methods)]
    info = {"rho": rhos, "eta": etas, "accuracy_percent": {}}
    if kind == "lt_grid":
        fig, axes = plt.subplots(3, 3, figsize=(8.1, 4.55))
        fig.subplots_adjust(
            left=0.095, right=0.915, top=0.928, bottom=0.215, hspace=0.25, wspace=0.245
        )
        for i, rho in enumerate(rhos):
            for j, label in enumerate(groups):
                ax = axes[i, j]
                frame_axes(ax, look)
                block = d[(d.rho == rho) & (d.group == label)]
                table = (
                    block.pivot(index="eta", columns="method", values="accuracy").loc[etas, methods]
                    * 100
                )
                info["accuracy_percent"][f"{rho:g} {label}"] = table.to_dict("list")
                for t, m in enumerate(methods):
                    ax.plot(
                        range(len(etas)),
                        table[m],
                        **stroke(look, t, m, marker=""),
                        lw=look.spec["line_width"] * 0.8,
                    )
                ax.set_xticks(range(0, len(etas), 2), [f"{v:g}" for v in etas[::2]])
                ax.tick_params(labelbottom=i == 2, labelsize="small", pad=1, length=2)
                ax.margins(y=0.09)
                if i == 0:
                    ax.set_title(label, pad=3)
                if j == 2:
                    ax.text(1.055, 0.5, f"ρ = {rho:g}", transform=ax.transAxes, va="center")
        axes[2, 1].set_xlabel("Head-Tail ratios (η)", labelpad=2)
        fig.supylabel("Accuracy (%)", fontsize="large", x=0.01)
        note = "行表示最大与最小训练类频数之比 ρ，列为总体、头部与尾部准确率；横轴为头尾类别数之比 η，按降序等距排列。"
    else:
        fig, axes = plt.subplots(1, 4, figsize=(8.65, 2.55))
        fig.subplots_adjust(left=0.066, right=0.991, bottom=0.27, top=0.9, wspace=0.325)
        for i, (ax, rho) in enumerate(zip(axes, rhos + [None])):
            frame_axes(ax, look)
            block = d[d.rho == rho] if rho is not None else d
            table = (
                block.groupby(["group", "method"]).accuracy.mean().unstack().loc[groups, methods]
                * 100
            )
            info["accuracy_percent"][str(rho) if rho else "all"] = table.to_dict("index")
            width = 0.8 / len(methods)
            for j, m in enumerate(methods):
                ax.bar(
                    np.arange(3) + (j - (len(methods) - 1) / 2) * width,
                    table[m],
                    width=width,
                    color=colors[j],
                    edgecolor=look.spec["ink"],
                    linewidth=0.52,
                )
            ax.set_xticks(range(3), groups)
            low, high = table.to_numpy().min(), table.to_numpy().max()
            pad = max(0.5, (high - low) * 0.09)
            ax.set_ylim(max(0, low - pad), high + pad)
            ax.set_title(f"ρ={rho:g}" if rho else "Average across ρ and η", pad=3)
            ax.tick_params(labelsize="small", pad=1, length=2)
            if not i:
                ax.set_ylabel("Accuracy (%)")
        note = (
            "前三幅在固定 ρ 下对 11 个 η 等权平均，末幅对全部配置等权平均。"
            "各面板纵轴按局部范围截断，比较时请读刻度，不按柱长判断相对倍数。"
        )
    fig.legend(
        handles=labels,
        loc="lower center",
        ncol=min(len(methods), 4),
        frameon=True,
        fancybox=False,
        handlelength=1.65,
        fontsize="small",
        columnspacing=1.15,
    )
    return fig, note, info


def plot_node_counts(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Separate six original labels and the additional nodes chosen by GraphSR."""
    data = validate(frame, "dataset architecture class labeled# added#")
    integers(data.added)
    require((data.labeled == 6).all(), "GraphSR Fig. 3 starts from six labeled nodes per class")
    groups = list(data.groupby("dataset", sort=False))
    fig, axes = panels(len(groups), 2, (3.43, 3.17), look)
    info = {}
    for index, (ax, (dataset, d)) in enumerate(zip(axes, groups)):
        complete(d, "architecture class")
        names = ordered(d, "architecture")
        labels = ordered(d, "class")
        require(
            len(labels) == 3 and len(names) == 2,
            "Need three minority classes and two architectures",
        )
        table = d.pivot(index="architecture", columns="class", values="added").loc[names, labels]
        info[dataset] = {"added": table.to_dict("index"), "total": (table + 6).to_dict("index")}
        for i, label in enumerate(labels):
            x = np.arange(len(names)) + (i - 1) * 0.218
            color = stroke(look, i, label)["color"]
            style = dict(color=color, ec="#727272", lw=0.54, width=0.218)
            ax.bar(x, 6, label=label, **style)
            ax.bar(x, table[label], bottom=6, hatch="////", **style)
            for tick, n in zip(x, table[label]):
                ax.text(tick, n + 6.15, str(int(n + 6)), ha="center", va="bottom")
        ax.set_xticks(range(2), names)
        ax.set_ylim(0, (6 + table.to_numpy().max()) * 1.28)
        ax.set(ylabel="Number of class", xlabel=f"({chr(97 + index)}) {dataset}")
        legend(ax, loc="best", fontsize="x-small")
    return (
        fig,
        "每个少数类从 6 个已标记节点开始，斜线部分为各架构额外选出的未标记节点，顶部为两者之和。",
        info,
    )


def plot_scale(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare exactly three paired runs for each oversampling scale."""
    d = validate(frame, "scale# method repeat auc#")
    complete(d, "scale method repeat")
    unit(d.auc)
    scales = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    require(
        sorted(d.scale.unique()) == scales and d.repeat.nunique() == 3,
        "Need six specified scales and three runs",
    )
    fig, axes = panels(1, 1, (4.5, 3.46), look)
    ax = axes[0]
    table = d.groupby(["method", "scale"]).auc.mean().unstack().loc[ordered(d, "method"), scales]
    for i, (name, row) in enumerate(table.iterrows()):
        ax.plot(scales, row, label=name, **stroke(look, i, name, marker="+" if i % 2 == 0 else "*"))
    ax.set(xticks=scales, xlabel="Upsampling Scale", ylabel="AUC-ROC Score")
    legend(ax, loc="upper left")
    return (
        fig,
        "各过采样尺度下三次运行的平均 ROC-AUC，固定原始训练不平衡比例；图中不另加原图没有的误差带。",
        {"scale": scales, "repeat": 3, "mean_auc": table.T.to_dict("list")},
    )


def plot_emco(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Macro-average categories after averaging five repeats in each category."""
    d = validate(frame, "text frequency category gamma# repeat recall# tnr# precision# sampling#")
    keys = ["recall", "tnr", "precision"]
    for key in keys:
        unit(d[key])
    gammas = [0, 0.01, 0.1, 1.0]
    require(
        set(d.text) == {"Full", "Titles"} and set(d.frequency) == {"low", "very low"},
        "Use Full/Titles and low/very low",
    )
    require(
        sorted(d.gamma.unique()) == gammas and d.repeat.nunique() == 5 and d.sampling.eq(0.2).all(),
        "Need gamma=0,.01,.1,1, five repeats and sampling=.2",
    )
    constant(d, "category", "frequency")
    require(d.frequency.nunique() == 2, "Missing frequency group")
    for _, group in d.groupby("frequency"):
        complete(group, "text category gamma repeat")
    fig, axes = panels(4, 2, (3.27, 2.7), look)
    info = {}
    for ax, (doc, frequency) in zip(
        axes, [(t, freq) for t in ("Full", "Titles") for freq in ("low", "very low")]
    ):
        block = d[(d.text == doc) & (d.frequency == frequency)]
        table = block.groupby(["category", "gamma"])[keys].mean().groupby(level="gamma").mean()
        for i, key in enumerate(keys):
            sty = stroke(look, i, key, marker=("o", "v", "^")[i], line=("--", ":", "--")[i])
            ax.plot(
                range(4),
                table[key],
                **sty,
                label=("Recall", "Tnr", "Precision")[i],
                lw=look.spec["line_width"] * 0.72,
            )
        ax.set_xticks(range(4), ["0.0", "0.01", "0.1", "1.0"])
        ax.set(xlabel="gamma", ylim=(0.1 if table.min().min() > 0.12 else 0.0, 1.025))
        ax.set_title(f"{doc}, {frequency} frequency categories", pad=2, fontsize="medium")
        ax.tick_params(direction="in", top=True, right=True)
        info[f"{doc} {frequency}"] = {
            "categories": block.category.nunique(),
            "macro": table.to_dict("list"),
        }
    legend(axes[0], loc="lower left", fontsize="small")
    return (
        fig,
        "正文与标题分别按类别频率分组。20% 采样率下各类别先平均五次重复，再宏平均；四个 γ 等间距展示，不代表等数值间隔。",
        {"gamma": gammas, "sampling": 0.2, "panels": info},
    )
