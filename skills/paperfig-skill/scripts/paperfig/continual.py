"""Replay budgets, final scaling weights and signed cross-task gradient rates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, validate
from .incremental import CIL_SCENARIOS
from .panels import complete, constant, integers, ordered, panels, stroke
from .style import Look

EXEMPLARS = (5, 10, 20)
VARIANTS = ("base", "plus")
ARRIVALS = {"CIFAR100": (10, (1, 3, 5, 7)), "TinyImageNet": (20, (1, 3, 10, 14))}
LWS_SIZES = {"Ordered": (50, 10, 10, 10, 10, 10), "Conventional": (50, 50)}


def memory_summary(frame: pd.DataFrame) -> dict:
    """Give each task one vote, including the initial block of 50 classes."""
    d = validate(
        frame,
        "scenario method variant exemplars# seen# accuracy_pct#",
        "scenario method variant exemplars seen",
    )
    require(set(d.scenario) == set(CIL_SCENARIOS), "Supply all three LT-CIL scenarios")
    require(set(d.exemplars) == set(EXEMPLARS), "Use 5, 10 and 20 stored exemplars per class")
    require(set(d.variant) == set(VARIANTS), "Pair each baseline with its two-stage variant")
    require(
        set(d.seen) == set(range(50, 101, 5)), "Use eleven checkpoints at 50, 55, ..., 100 classes"
    )
    require(d.accuracy_pct.between(0, 100).all(), "Use per-stage class-average percentages")
    complete(d, "scenario method variant exemplars seen")
    methods = ordered(d, "method")
    require(
        1 <= len(methods) <= 3 and all(not m.endswith("+") for m in methods),
        "Use one to three base method names without a trailing +",
    )
    scores = d.groupby(["scenario", "method", "variant", "exemplars"]).accuracy_pct.mean().unstack()
    result = {"seen": list(range(50, 101, 5)), "exemplars": list(EXEMPLARS), "panels": {}}
    for scenario in CIL_SCENARIOS:
        result["panels"][scenario] = {
            name: {
                variant: scores.loc[(scenario, name, variant), list(EXEMPLARS)].tolist()
                for variant in VARIANTS
            }
            for name in methods
        }
    return result


def plot_exemplar_sweep(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot the two-stage intervention within each method, not as a new budget."""
    stats = memory_summary(frame)
    fig, axes = panels(3, 3, (3.9, 3.2), look, True)
    for i, (ax, (scenario, curves)) in enumerate(zip(axes, stats["panels"].items())):
        for j, (name, pair) in enumerate(curves.items()):
            for variant, values in pair.items():
                label = name + ("+" if variant == "plus" else "")
                style = stroke(
                    look,
                    j,
                    label,
                    marker=("o", "s", "^")[j] if look.spec["palette"] == "mono" else "o",
                )
                style["linestyle"] = "-" if variant == "plus" else "--"
                ax.plot(
                    EXEMPLARS,
                    values,
                    label=label,
                    **style,
                    lw=look.spec["line_width"] * 0.68,
                    ms=3.6,
                )
        ax.set_xticks(EXEMPLARS)
        title = scenario + (" CIL" if i == 0 else " LT-CIL")
        ax.set(xlabel=f"Exemplars per class\n({chr(97 + i)}) {title}", ylabel="Accuracy (%)")
        ax.legend(
            ncols=len(curves),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            frameon=False,
            fontsize=7.2,
            columnspacing=0.8,
            handlelength=1.45,
        )
    return (
        fig,
        (
            "从左到右是常规、有序长尾和乱序长尾类增量协议。横轴为每类保留的样本数。"
            "各阶段先对所有已见类准确率取宏平均，纵轴再等权平均包括首阶段在内的 11 个阶段。"
            "虚线为基线，实线与加号为相同方法的两阶段版本。不能按终点成绩或累计测试量加权替代。"
        ),
        stats,
    )


def scale_summary(frame: pd.DataFrame) -> dict:
    """Preserve task arrival order and per-class learned scalars at the last task."""
    d = validate(frame, "scenario class index# introduced# scale#", "scenario class")
    require(set(d.scenario) == set(LWS_SIZES), "Supply Ordered and Conventional")
    require(not d.duplicated(["scenario", "index"]).any(), "Duplicate arrival position")
    require(d["class"].nunique() == 100, "Use the same 100 classes in both runs")
    result = {}
    for scenario, sizes in LWS_SIZES.items():
        rows = d[d.scenario == scenario].sort_values("index")
        require(rows["index"].tolist() == list(range(1, 101)), "Use one-based arrival order")
        expected = np.repeat(np.arange(1, len(sizes) + 1), sizes)
        require(
            np.array_equal(rows.introduced, expected), "Task assignment contradicts block sizes"
        )
        result[scenario] = {
            "class": rows["class"].tolist(),
            "scale": rows.scale.tolist(),
            "task": expected.tolist(),
            "sizes": list(sizes),
        }
    return result


def plot_lws_weights(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show per-class scaling parameters, not classifier norms or class counts."""
    stats = scale_summary(frame)
    fig, axes = panels(2, 2, (4.18, 3.03), look)
    for j, (ax, (name, values)) in enumerate(zip(axes, stats.items())):
        for task in range(1, len(values["sizes"]) + 1):
            idx = np.flatnonzero(np.asarray(values["task"]) == task)
            ax.bar(
                idx + 1,
                np.asarray(values["scale"])[idx],
                width=0.65,
                color=look.color(task - 1),
                label=f"Task {task}",
                lw=0,
            )
        ax.set_xticks([])
        ax.set_xlim(0, 101)
        if not j:
            lo, hi = min(values["scale"]), max(values["scale"])
            pad = max((hi - lo) * 0.07, 0.04)
            ax.set_ylim(min(0.9, lo - pad), max(2, hi + pad))
        else:
            ax.set_ylim(min(0, min(values["scale"]) * 1.05), max(1.65, max(values["scale"]) * 1.04))
        caption = "Ordered Long-tailed CIL" if j == 0 else "Conventional CIL"
        ax.set_xlabel(f"({chr(97 + j)}) {caption}")
        ax.tick_params(labelsize=7)
    return (
        fig,
        (
            "末任务训练后按到达顺序显示 100 个类别的 LWS 标量。左侧有序长尾为 50 类后接五组各 10 类，"
            "右侧常规协议为两组各 50 类。颜色分隔初次引入的任务。两幅纵轴不同，左图按原图局部放大。"
            "标量不是分类器权重的范数，也不等同于逐类准确率。"
        ),
        stats,
    )


def pn_summary(frame: pd.DataFrame) -> dict:
    """Apply Guo et al. Equations 3–5 to class-level signed gradient means."""
    keys = "dataset origin task class"
    d = validate(frame, "dataset origin# task# class pos_mean# neg_mean#", keys)
    require(set(d.dataset) == set(ARRIVALS), "Expected CIFAR100 and TinyImageNet")
    for col in ("task", "origin"):
        integers(d[col], 1)
    require(
        d.pos_mean.between(0, 1).all() and d.neg_mean.between(-1, 0).all(),
        "Use P >= 0 and N <= 0, not magnitudes or gradient norms",
    )
    constant(d, "dataset class", "origin")
    result = {}
    for dataset, (stop, origins) in ARRIVALS.items():
        sub = d[d.dataset == dataset]
        if dataset == "CIFAR100":
            sub = validate(sub, "correct# total#")
            integers(sub.correct)
            integers(sub.total, 1)
            require((sub.correct <= sub.total).all(), "Correct exceeds total")
            constant(sub, "class", "total")
        require(set(sub.origin) == set(origins), "Incorrect task cohorts")
        result[dataset] = {}
        for origin in origins:
            block = sub[sub.origin == origin]
            steps = list(range(origin, stop + 1))
            require(
                block["class"].nunique() == 10 and sorted(block.task.unique()) == steps,
                "Require exactly ten cohort classes at every stage from their arrival",
            )
            complete(block, "class task")
            by_task = block.groupby("task", sort=True)
            p = by_task.pos_mean.mean()
            n = by_task.neg_mean.mean()
            require(n.lt(0).all(), "PN undefined for a zero negative-gradient denominator")
            ratio = p / n
            require(np.isfinite(ratio).all(), "Nonfinite PN ratio")
            result[dataset][str(origin)] = {
                "tasks": steps,
                "positive": p.tolist(),
                "negative": n.tolist(),
                "pn": ratio.tolist(),
            }
            if dataset == "CIFAR100":
                acc = 100 * by_task.correct.sum() / by_task.total.sum()
                result[dataset][str(origin)]["accuracy_pct"] = acc.tolist()
    return result


def plot_task_gradients(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot PN ratios by cohort and the corresponding CIFAR-100 accuracies."""
    stats = pn_summary(frame)
    fig, axes = panels(3, 3, (3.68, 2.99), look, True)
    for index, (ax, dataset, key) in enumerate(
        zip(axes, ["CIFAR100", "TinyImageNet", "CIFAR100"], ["pn", "pn", "accuracy_pct"])
    ):
        for i, (origin, record) in enumerate(stats[dataset].items()):
            line = stroke(look, i, f"Task {origin}", marker="")
            ax.plot(
                record["tasks"],
                record[key],
                label=f"Task {origin} classes",
                **line,
                lw=look.spec["line_width"] * 0.72,
            )
        stop = ARRIVALS[dataset][0]
        ax.set_xticks(range(1, stop + 1))
        ax.tick_params(labelsize=7 if stop == 10 else 6.2)
        ax.set_xlabel(f"Task\n({chr(65 + index)}) {dataset}")
        ax.set_ylabel("Rate" if key == "pn" else "Accuracy (%)")
        ax.legend(loc="best", fontsize=6.8, frameon=True, handlelength=1.55)
    return (
        fig,
        (
            "左、中分别是 CIFAR-100 和 TinyImageNet 上四个初次引入任务的有符号 PN 比，右为 CIFAR-100 相同类别组的测试准确率。"
            "每阶段先对组内 10 个类别分别平均正、负交叉熵 logit 梯度，再取正均值除以负均值。"
            "每条曲线从本组出现时开始。PN 不是梯度范数、跨任务累计 A-PN 或遗忘率。"
        ),
        stats,
    )
