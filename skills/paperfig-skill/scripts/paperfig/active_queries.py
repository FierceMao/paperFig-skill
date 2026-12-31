"""Label-efficient active learning: query yield, pool accuracy and rare classes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

GALAXY_TASKS = {"CIFAR-10": 3, "CIFAR-100": 10, "SVHN": 2}
ONE_RUN = {"SIMILAR", "SIMILAR (FLQMI)", "BAIT", "BADGE"}
BUDGETS = np.arange(100, 5001, 100)
NOISE = [0, 0.1, 0.15]


def _mean_se(records: pd.DataFrame, expected: int, smooth: bool) -> dict:
    """Smooth each run independently, then aggregate at aligned budgets."""
    complete(records, "run budget")
    table = records.pivot(index="budget", columns="run", values="value").sort_index()
    require(table.shape[1] == expected, f"Expected {expected} run(s) per method")
    if smooth:
        require(np.array_equal(table.index, BUDGETS), "GALAXY uses 50 batches of 100")
        table = table.rolling(10, min_periods=1).mean()
    return {
        "n": expected,
        "budget": table.index.tolist(),
        "mean": table.mean(axis=1).tolist(),
        "se": table.sem(axis=1).tolist() if expected > 1 else None,
    }


def _draw(ax, stats: dict, name: str, i: int, look: Look, marker: str) -> None:
    """Draw standard errors only for replicated methods."""
    x, mean = stats["budget"], np.asarray(stats["mean"])
    style = stroke(
        look, i, name, marker=marker, line="--" if name in ONE_RUN or name == "Random" else "-"
    )
    if stats["se"] is not None:
        se = np.asarray(stats["se"])
        ax.fill_between(
            x, mean - se, mean + se, color=style["color"], alpha=look.spec["band_alpha"]
        )
    ax.plot(x, mean, **style, label=name, ms=2.55, lw=1.02)


def plot_pool_accuracy(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compute class-macro accuracy first, not a micro score dominated by 'other'."""
    noise = kind == "query_noise"
    key = "noise" if noise else "scenario"
    d = validate(
        frame, ("noise#" if noise else "scenario") + " method run budget# label support# correct#"
    )
    for col in ("budget", "support", "correct"):
        integers(d[col], 0 if col == "correct" else 1)
    require(d.correct.le(d.support).all(), "More correct predictions than examples")
    levels = NOISE if noise else list(GALAXY_TASKS)
    require(set(d[key]) == set(levels), f"Expected settings {levels}")
    names = ordered(d, "method")
    require(2 <= len(names) <= 10, "Compare 2–10 query methods")
    fig, axes = panels(3, 3, (3.77, 3.2), look, grid=noise)
    stats = {"moving_window": None if noise else 10, "panels": {}}
    budgets = np.sort(d.budget.unique())
    require(len(budgets) >= 2, "Need repeated budget observations")
    if noise:
        constant(d, "label", "support")
        require(d.label.nunique() == 2, "Use the same two classes at all noise levels")
    d["per_class"] = d.correct / d.support
    for i, (level, ax) in enumerate(zip(levels, axes)):
        block = d[d[key] == level]
        n_classes = 2 if noise else GALAXY_TASKS[level]
        require(
            block.label.nunique() == n_classes and set(block.method) == set(names),
            f"Expected all methods and {n_classes} classes in {level}",
        )
        constant(block, "label", "support")
        record = {}
        for j, name in enumerate(names):
            sub = block[block.method == name]
            complete(sub, "run budget label")
            require(
                set(sub.label) == set(block.label) and set(sub.budget) == set(budgets),
                "Missing class or label budget",
            )
            rows = (
                sub.groupby(["run", "budget"], as_index=False)
                .per_class.mean()
                .rename(columns={"per_class": "value"})
            )
            n = 4 if noise or name not in ONE_RUN else 1
            record[name] = _mean_se(rows, n, not noise)
            _draw(ax, record[name], name, j, look, "" if noise else "o")
        stats["panels"][str(level)] = record
        section = f"CIFAR-100, noise {level:.0%}" if noise else f"{level}, {n_classes} classes"
        ax.set(xlabel=f"Number of Labels\n({chr(97 + i)}) {section}", ylabel="Balanced Accuracy")
    legend(axes[-1], loc="best", fontsize="x-small")
    detail = (
        "三栏为 0%、10%、15% 标签噪声，按四次试验取均值和标准误，不平滑。"
        if noise
        else "对各次运行作 10 点后向移动平均，再求均值；四次运行的方法标示标准误，单次运行不画阴影。"
    )
    return (
        fig,
        (
            "横轴为累计标注数，纵轴为各类别正确率的等权均值。"
            + detail
            + (
                "评估标签与查询标签分开记录。"
                if noise
                else "这是原论文的样本池评估，不是独立测试集。"
            )
        ),
        stats,
    )


def plot_yield(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Count actual in-distribution queries before any smoothing is applied."""
    d = validate(frame, "method run budget# added_in#")
    integers(d.budget, 1)
    integers(d.added_in)
    require(d.added_in.le(100).all(), "Cannot acquire more than 100 in one batch")
    require(2 <= d.method.nunique() <= 10, "Compare 2–10 query methods")
    fig, (ax,) = panels(1, 1, (5.08, 3.8), look)
    stats = {"moving_window": 10, "methods": {}}
    for j, name in enumerate(ordered(d, "method")):
        block = d[d.method == name].sort_values(["run", "budget"]).copy()
        block["value"] = block.groupby("run").added_in.cumsum()
        rec = _mean_se(block, 1 if name in ONE_RUN else 4, True)
        table = block.pivot(index="budget", columns="run", values="value").sort_index()
        rec["raw_mean"] = table.mean(axis=1).tolist()
        stats["methods"][name] = rec
        _draw(ax, rec, name, j, look, "o")
    ax.set(
        xlabel="Number of Labels",
        ylabel="Number of In-distribution Labels",
        xlim=(0, 5050),
        ylim=(0, None),
    )
    legend(ax, loc="upper left", fontsize="x-small")
    return (
        fig,
        (
            "CIFAR-10 三类查询设计中，每 100 个新标注计一次前两类的合计新增数。先在每次运行内累计，"
            "再采用 10 点后向移动平均并跨运行求均值，四次运行的方法显示标准误。审计另存未平滑的累计均值。"
        ),
        stats,
    )


def plot_acquisition_bins(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare groups of 100 classes in training-frequency order."""
    d = validate(frame, "method class_index# train_n# correct# total#")
    for col in ("class_index", "train_n", "correct", "total"):
        integers(d[col], 0 if col in ("class_index", "correct") else 1)
    complete(d, "method class_index")
    constant(d, "class_index", "train_n")
    constant(d, "class_index", "total")
    require(d.correct.le(d.total).all(), "Correct exceeds class support")
    names = ordered(d, "method")
    require(
        len(names) == 3 and d.class_index.nunique() == 1000, "Use three methods and 1000 classes"
    )
    classes = d.drop_duplicates("class_index").sort_values(
        ["train_n", "class_index"], ascending=[False, True]
    )
    labels = [f"{a + 1}-{a + 100}" for a in range(0, 1000, 100)]
    x = np.arange(10)
    fig, (ax,) = panels(1, 1, (10.1, 4.3), look)
    stats = {"class_order": classes.class_index.tolist(), "bins": labels, "accuracy": {}}
    for j, name in enumerate(names):
        block = d[d.method == name].set_index("class_index").loc[classes.class_index]
        values = (block.correct / block.total).to_numpy().reshape(10, 100).mean(axis=1)
        stats["accuracy"][name] = values.tolist()
        bars = ax.bar(x + (j - 1) * 0.267, values, 0.26, color=look.color(j), label=name)
        ax.bar_label(bars, fmt="%.2f", padding=1, fontsize="x-small")
    lo, hi = np.min(list(stats["accuracy"].values())), np.max(list(stats["accuracy"].values()))
    ax.set(
        xticks=x,
        xticklabels=labels,
        xlabel="Class Range (Most to Least Frequent)",
        ylabel="Accuracy",
        ylim=(min(0.4, max(0, lo - 0.025)), min(1.12, max(0.85, hi + 0.115))),
    )
    ax.tick_params(axis="x", labelrotation=45)
    if look.spec["grid"]:
        ax.grid(axis="y", ls="--", lw=0.56)
    legend(ax, loc="upper right", fontsize="x-small")
    return (
        fig,
        (
            "按原训练集中各类频次从高到低排序，每 100 类一组，组内各类正确率等权平均。"
            "三种查询方案使用相同分组和评估支持数。标注为每组准确率，纵轴根据数据局部放大。"
        ),
        stats,
    )
