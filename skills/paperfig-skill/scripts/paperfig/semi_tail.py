"""Long-tail classifier heads and labeled-versus-unlabeled distribution studies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look, cell_text

RATIOS = (100, 80, 60, 40, 20, 1, 1 / 20, 1 / 40, 1 / 60, 1 / 80, 1 / 100)


def plot_heads(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use fixed training-frequency groups for every classifier and sampler."""
    d = validate(frame, "sampler head class train_n# correct# total#")
    complete(d, "sampler head class")
    for key in ("total", "train_n"):
        integers(d[key], 1)
        constant(d, "class", key)
    integers(d.correct)
    require((d.correct <= d.total).all(), "Impossible class counts")
    names = ordered(d, "sampler")
    heads = ["Joint", "NCM", "cRT", "tau-norm"]
    require(
        set(d["head"]) == set(heads) and len(names) == 4,
        "Use four representation samplers and Joint, NCM, cRT, tau-norm",
    )
    fig, axes = plt.subplots(1, 4, figsize=(10.35, 2.65))
    fig.subplots_adjust(top=0.75, bottom=0.14, wspace=0.3)
    stats = {}
    masks = [d.train_n.gt(100), d.train_n.between(20, 100), d.train_n.lt(20), d.train_n.gt(0)]
    for j, (label, mask) in enumerate(zip(("Many", "Medium", "Few", "All"), masks)):
        part = d[mask]
        require(len(part) > 0, f"No {label} classes")
        acc = part.groupby(["sampler", "head"])[["correct", "total"]].sum()
        scores = 100 * acc.correct / acc.total
        ax = axes[j]
        stats[label] = {"classes": int(part["class"].nunique()), "accuracy_pct": {}}
        for i, method in enumerate(names):
            y = scores.loc[method].reindex(heads).to_numpy()
            stats[label]["accuracy_pct"][method] = y.tolist()
            ax.plot(
                np.arange(4),
                y,
                **stroke(look, i, method, marker=("D", "s", "^", "o")[i]),
                label=method,
                lw=0.86,
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(4), ["Joint", "NCM", "cRT", "τ-norm"], fontsize="small")
        ax.tick_params(length=0, labelsize="small")
        ax.set_title(label, weight="bold")
        ax.margins(y=0.16)
        if look.spec["grid"]:
            ax.grid(True, axis="y", ls=":", lw=0.7, color=look.spec["muted"])
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, columnspacing=1.5)
    return (
        fig,
        (
            "按训练样本数分为多样本类（超过 100）、中等类（20 至 100）、少样本类（不足 20）及全部类。"
            "各面板比较四种表征采样和四种分类头，组内按测试样本数加权；纵轴独立缩放。"
        ),
        stats,
    )


def plot_ssl_grid(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep labeled support, labeled skew and unlabeled skew on separate axes."""
    d = validate(frame, "n1# labeled_ir# unlabeled_ir# method accuracy#")
    unit(d.accuracy)
    complete(d, "n1 labeled_ir unlabeled_ir method")
    rates = [1, 50, 100, 150]
    methods = ordered(d, "method")
    require(
        len(methods) == 3
        and set(d.n1) == {500, 1500}
        and set(d.labeled_ir) == {50, 100, 150}
        and sorted(d.unlabeled_ir.unique()) == rates,
        "Use the complete Adsh 2×3×4 design and three methods",
    )
    fig, axes = panels(6, 3, (3.27, 2.59), look)
    stats = {}
    for j, (n, ir) in enumerate((a, b) for a in (1500, 500) for b in (50, 100, 150)):
        ax = axes[j]
        block = d[(d.n1 == n) & (d.labeled_ir == ir)]
        name = f"n1={n}, labeled_ir={ir}"
        stats[name] = {}
        for i, m in enumerate(methods):
            y = block[block.method == m].sort_values("unlabeled_ir").accuracy.to_numpy() * 100
            stats[name][m] = y.tolist()
            ax.plot(
                range(4),
                y,
                label=m,
                **stroke(look, i, m, marker="s", line="-" if not i else "--"),
                lw=1.6,
            )
        ax.set_xticks(range(4), rates)
        ax.set(
            xlabel=f"Unlabeled IR\n({chr(97 + j)}) N1 = {n}, labeled IR = {ir}",
            ylabel="Accuracy (%)",
        )
        ax.margins(y=0.11)
        legend(ax, loc="lower center", framealpha=0.86)
    return (
        fig,
        (
            "两行按有标签首类样本数分层，三列按有标签不平衡比区分。横轴为无标签集不平衡比，"
            "四个设定等距排列，纵轴为保持均衡的测试集准确率。"
        ),
        {"unlabeled_ir": rates, "accuracy_pct": stats},
    )


def plot_prior_path(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Follow ordered first-to-last class ratios through uniform and reversed skew."""
    d = validate(frame, "method repeat ratio_num# ratio_den# accuracy#")
    unit(d.accuracy)
    integers(d.ratio_num, 1)
    integers(d.ratio_den, 1)
    d["ratio"] = d.ratio_num / d.ratio_den
    complete(d, "method repeat ratio")
    names = ordered(d, "method")
    require(
        len(names) == 2
        and d.repeat.nunique() == 3
        and sorted(d.ratio.unique(), reverse=True) == list(RATIOS),
        "Use two methods, three repeats and 11 directional ratios",
    )
    fig, (ax,) = panels(1, 1, (4.53, 3.43), look)
    stats = {"directional_ratios": list(RATIOS), "methods": {}}
    for j, name in enumerate(names):
        table = (
            d[d.method == name].groupby("ratio").accuracy.agg(["mean", "std"]).reindex(RATIOS) * 100
        )
        sty = stroke(look, j, name, marker="s")
        ax.plot(range(11), table["mean"], label=name, **sty, mfc="none", mew=1.05)
        stats["methods"][name] = {
            "mean_pct": table["mean"].tolist(),
            "sample_sd_pct": table["std"].tolist(),
        }
    ax.set_xticks(
        range(11),
        ["100", "80", "60", "40", "20", "1", "1/20", "1/40", "1/60", "1/80", "1/100"],
        fontsize="x-small",
    )
    ax.set(xlabel="Imbalance ratio for unlabeled set", ylabel="Top-1 accuracy (%)")
    ax.tick_params(direction="in")
    legend(ax, loc="lower left")
    return (
        fig,
        (
            "横轴为无标签集中按有标签类序排列的首类与末类的设计数量比，从同向偏斜经均匀至反向偏斜。"
            "各点为三次独立运行的平均测试准确率，按原图不额外绘制误差带；样本标准差见审计记录。"
        ),
        stats,
    )


def plot_test_confusion(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use test truth as rows, unlike the column-conditioned DARP diagnostic."""
    d = validate(frame, "setting method id truth prediction")
    complete(d, "setting method id")
    constant(d, "id", "truth")
    methods = ordered(d, "method")
    labels = ordered(d, "truth")
    require(
        set(d.setting) == {"uniform", "reversed"} and len(methods) == 2,
        "Need two methods and both settings",
    )
    require(
        2 <= len(labels) <= 12 and set(d.prediction) <= set(labels),
        "Use 2–12 test classes with no unknown predictions",
    )
    fig, axes = panels(4, 2, (3.42, 3.34), look)
    cmap = plt.get_cmap("Reds") if look.source_colors(kind) else look.heatmap()
    stats = {"labels": labels, "true_class_axis": "rows", "matrices": {}}
    for r, setting in enumerate(("uniform", "reversed")):
        stats["matrices"][setting] = {}
        for col, name in enumerate(methods):
            j = 2 * r + col
            block = d[(d.setting == setting) & (d.method == name)]
            cm = pd.crosstab(block.truth, block.prediction).reindex(
                index=labels, columns=labels, fill_value=0
            )
            values = cm.div(cm.sum(axis=1), axis=0).to_numpy()
            stats["matrices"][setting][name] = {
                "counts": cm.to_numpy().tolist(),
                "normalized": values.tolist(),
            }
            ax = axes[j]
            im = ax.imshow(values, vmin=0, vmax=1, cmap=cmap, interpolation="nearest")
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(
                top=True,
                labeltop=True,
                bottom=False,
                labelbottom=False,
                pad=1.3,
                labelsize="x-small",
                length=0,
            )
            for (row, c), value in np.ndenumerate(values):
                label = "0" if value == 0 else ("<.01" if value < 0.005 else f"{value:.2f}")
                ax.text(
                    c,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=look.spec["font_size"] * min(0.88, 6.9 / len(labels)),
                    color=cell_text(cmap(value)),
                )
            ax.set(
                xlabel=f"Predicted label\n({chr(97 + j)}) {name} for {setting}", ylabel="True label"
            )
        fig.colorbar(im, ax=list(axes[2 * r : 2 * r + 2]), shrink=0.92, pad=0.018, fraction=0.032)
    return (
        fig,
        (
            "上、下排分别采用均匀和反向长尾的无标签训练分布；两列方法在同一有标签测试集上评价。"
            "各行对应真实类别、各列对应预测类别，逐行归一。使用硬预测，非未标注集的软伪标签。"
        ),
        stats,
    )
