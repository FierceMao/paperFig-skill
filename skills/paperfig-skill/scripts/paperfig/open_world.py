"""Long-tailed open-world diagnostics with fixed upstream operating points."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look


def plot_ood_errors(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Overlay training counts with false rejection and false acceptance counts."""
    d = validate(frame, "method label train_n# id_rejected# ood_accepted#")
    complete(d, "method label")
    constant(d, "label", "train_n")
    integers(d.train_n, 1)
    integers(d.id_rejected)
    integers(d.ood_accepted)
    names = ordered(d, "method")
    require(2 <= len(names) <= 5 and d.label.nunique() >= 2, "Use 2–5 methods and >=2 ID classes")
    prior = d.drop_duplicates("label").sort_values(["train_n", "label"], ascending=[False, True])
    x = np.arange(len(prior))
    train = prior.train_n.to_numpy()
    fig, axes = panels(2 * len(names), len(names), (2.5, 1.96), look)
    stats = {"classes": prior.label.tolist(), "train_n": train.tolist(), "counts": {}}
    for j, name in enumerate(names):
        block = d[d.method == name].set_index("label").loc[prior.label]
        stats["counts"][name] = {}
        for row, (field, key) in enumerate(
            [("id_rejected", "ID Labels"), ("ood_accepted", "OOD Preds")]
        ):
            ax = axes[row * len(names) + j]
            y = block[field].to_numpy()
            stats["counts"][name][field] = y.tolist()
            for values, index, label in [(train, 0, "Prior Freq"), (y, row + 1, key)]:
                color = look.color(index)
                ax.fill_between(x, values, color=color, alpha=0.55 if index else 0.45)
                ax.plot(x, values, color=color, lw=1.18, label=label)
            ax.set(
                xticks=[],
                xlim=(0, x[-1]),
                ylim=(0, 1.09 * max(train.max(), d[field].max())),
                xlabel="Classes",
                ylabel="Number" if not j else "",
            )
            if not row:
                ax.text(0.5, 1.025, name, transform=ax.transAxes, ha="center", va="bottom")
            legend(ax, loc="upper right")
    return (
        fig,
        (
            "各列对应不同检测方法，已知类按训练频数降序排列。上排按真实类统计错拒的分布内样本，"
            "下排按预测类统计误收的分布外样本。两排均叠加训练数量，不表示按类条件错误率。"
        ),
        stats,
    )


def plot_adapt(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Average six independent OOD AUCs at each TTA mixture, without pooling."""
    d = validate(frame, "method ood_set ood_fraction# auc#")
    complete(d, "method ood_set ood_fraction")
    unit(d.ood_fraction)
    unit(d.auc)
    x = np.sort(d.ood_fraction.unique())
    require(d.ood_set.nunique() == 6, "Supply six OOD benchmarks at each mixture")
    require(
        len(x) >= 3 and x[0] == 0 and x[-1] == 1,
        "Include both endpoints and an intermediate mixture",
    )
    require(2 <= d.method.nunique() <= 6, "Compare 2–6 TTA methods")
    fig, (ax,) = panels(1, 1, (4.1, 3.2), look)
    stats = {"ood_sets": ordered(d, "ood_set"), "ood_fraction": x.tolist(), "auc_pct": {}}
    for i, method in enumerate(ordered(d, "method")):
        v = d[d.method == method].groupby("ood_fraction").auc.mean().reindex(x) * 100
        stats["auc_pct"][method] = v.tolist()
        ax.plot(x, v, lw=1.03, **stroke(look, i, method, marker=""), label=method)
    ax.set(xlabel="OOD Samples", ylabel="AUC (%)", xticks=np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    legend(ax, loc="best")
    return (
        fig,
        (
            "随测试时适应输入中真实分布外样本比例增加，分别计算六个分布外数据集上的检测 AUC，"
            "再对六个值取等权平均。连线连接实际输入的混合比例。"
        ),
        stats,
    )
