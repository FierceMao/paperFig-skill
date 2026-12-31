"""Incremental gradient magnitudes and subgroup AUROC optimization traces."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .data import require, unit, validate
from .panels import complete, constant, integers, panels, stroke
from .style import Look

PROCEDURES = {"mistake": 50, "permutation": 25}
OBJECTIVES = ["AUROC", "AUPRC"]
PREVALENCES = ["low", "high"]


def plot_metric_paths(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot observed per-group AUROC even for an AUPRC optimization objective."""
    d = validate(frame, "procedure objective prevalence draw step# auroc#")
    unit(d.auroc)
    integers(d.step)
    require(
        set(d.procedure) == set(PROCEDURES)
        and set(d.objective) == set(OBJECTIVES)
        and set(d.prevalence) == set(PREVALENCES),
        "Need both procedures, objectives and groups",
    )
    fig, axes = panels(4, 2, (3.6, 2.5), look)
    stats = {"draws": 20, "quantiles": [0.05, 0.95], "panels": {}}
    handles = []
    for i, (method, n) in enumerate(PROCEDURES.items()):
        rows = d[d.procedure == method]
        complete(rows, "objective prevalence draw step")
        steps = np.sort(rows.step.unique())
        require(
            rows.draw.nunique() == 20
            and set(rows.objective) == set(OBJECTIVES)
            and set(rows.prevalence) == set(PREVALENCES),
            "Match 20 draws across both goals and groups",
        )
        require(
            np.array_equal(steps, np.arange(n)) or np.array_equal(steps, np.arange(n + 1)),
            f"Expected steps 0 to {n - 1}, with an optional last observation at {n}",
        )
        for j, goal in enumerate(OBJECTIVES):
            ax = axes[2 * i + j]
            if look.source_colors(kind):
                ax.set_facecolor("#E5ECF6")
                for spine in ax.spines.values():
                    spine.set_visible(False)
            if look.spec["grid"]:
                ax.grid(
                    color="white" if look.source_colors(kind) else look.spec["grid_color"], lw=0.74
                )
            rec = {"step": steps.tolist()}
            block = rows[rows.objective == goal]
            for k, g in enumerate(PREVALENCES):
                table = (
                    block[block.prevalence == g]
                    .pivot(index="step", columns="draw", values="auroc")
                    .reindex(steps)
                )
                v = table.to_numpy()
                avg = v.mean(axis=1)
                a, b = np.quantile(v, [0.05, 0.95], axis=1, method="linear")
                rec[g] = {"mean": avg.tolist(), "q05": a.tolist(), "q95": b.tolist()}
                label = f"{g.title()}-prevalence Group"
                style = stroke(look, k, label, marker="")
                ax.fill_between(steps, a, b, color=style["color"], alpha=look.spec["band_alpha"])
                (curve,) = ax.plot(steps, avg, label=label, **style, lw=1.2)
                if not i and not j:
                    handles.append(curve)
            stats["panels"][method + "_" + goal] = rec
            description = ("Mistakes Fixed", "Permutation optimization")[i]
            ax.set_title(f"{chr(97 + 2 * i + j)}) {description} by {goal}", pad=5)
            ax.set(ylabel="AUROC (5%–95%)", xlabel="Step" if i else "", xlim=(0, steps[-1]))
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize="small")
    return (
        fig,
        (
            "上排为逐项纠错，下排为排列优化；左、右列分别以 AUROC、AUPRC 为优化目标。"
            "所有面板都显示两个子群各自的 AUROC。线为 20 个随机数据集的均值，"
            "带为第 5 至第 95 百分位数，不是均值的标准误区间。"
        ),
        stats,
    )


def plot_replay_gradients(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Connect old and new classifier-column norms within the same training stage."""
    d = validate(frame, "task# class_index# observation train_n# grad_l2#")
    for col in ("task", "class_index", "train_n"):
        integers(d[col], 1)
    require(
        set(d.task) == {1, 2, 3} and d.grad_l2.ge(0).all(), "Use three tasks and nonnegative norms"
    )
    constant(d, "task class_index", "train_n")
    require(
        d[d.class_index <= (d.task - 1) * 5].train_n.eq(20).all(),
        "Use 20 exemplars per previously learned class",
    )
    fig, (top, bottom) = panels(2, 1, (6.28, 1.98), look, grid=True)
    stats = {}
    glyphs = []
    for j in range(3):
        block = d[d.task == j + 1]
        complete(block, "class_index observation")
        keys = np.arange(1, (j + 1) * 5 + 1)
        require(
            set(block.class_index) == set(keys), "Use five new classes and all old ones per task"
        )
        summary = (
            block.groupby("class_index")
            .agg(count=("train_n", "first"), norm=("grad_l2", "mean"))
            .loc[keys]
        )
        color = look.color(j)
        offset = (j - 1) * 0.25
        top.bar(
            keys + offset, summary["count"], width=0.25, color=color, ec=look.spec["ink"], lw=0.55
        )
        old = keys <= 5 * j
        old_x = keys[old]
        if old_x.size:
            bottom.plot(old_x, summary["norm"][old], marker="s", ms=4.3, color=color, lw=1.05)
        bottom.plot(keys[~old], summary["norm"][~old], marker="o", ms=4.6, color=color, lw=1.05)
        glyphs.append(Line2D([], [], lw=4, color=color, label=f"Task {j + 1}"))
        stats[str(j + 1)] = {
            "class_index": keys.tolist(),
            "mean_grad_l2": summary["norm"].tolist(),
            "train_n": summary["count"].tolist(),
            "observations": block.observation.nunique(),
        }
    for ax in (top, bottom):
        ax.set(xlim=(0.4, 15.6), xticks=range(1, 16), ylim=(0, None))
        for sep in (5.5, 10.5):
            ax.axvline(sep, ls="--", lw=0.66, color=look.spec["muted"])
    top.tick_params(labelbottom=False)
    top.set_title("Number of training samples per class", loc="left")
    bottom.set(xlabel="Class Index")
    bottom.set_title("Average magnitude of gradients", loc="left")
    glyphs += [
        Line2D([], [], marker=marker, ms=4, color=look.spec["muted"], label=label)
        for marker, label in [("o", "New classes"), ("s", "Learned classes")]
    ]
    fig.legend(handles=glyphs, loc="outside upper center", ncols=5, fontsize="small")
    return (
        fig,
        (
            "每个任务新增五类。上排为各阶段当前训练样本数，旧类每类回放 20 个样本。"
            "下排为任务结束时按类统计的交叉熵分类头梯度 L2 范数的观测均值，"
            "圆点为新类、方块为已学类。类别顺序为进入模型的次序。"
        ),
        stats,
    )
