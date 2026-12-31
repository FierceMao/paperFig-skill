"""Client label partitions and local versus aggregated model evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import require, validate
from .panels import complete, constant, integers, legend, ordered, panels
from .style import Look, cell_text


def plot_client_counts(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare equal-sized label shards and per-label Dirichlet allocations."""
    d = validate(frame, "partition client label count#")
    integers(d["count"])
    complete(d, "partition client label")
    require(set(d.partition) == {"quantity", "distribution"}, "Expected quantity and distribution")
    clients = ordered(d, "client")
    labels = ordered(d, "label")
    require(
        2 <= len(clients) <= 20 and 2 <= len(labels) <= 24,
        "Use 2–20 clients and 2–24 classes per pair",
    )
    totals = d.groupby(["partition", "label"])["count"].sum().unstack("partition")
    require(
        totals.quantity.gt(0).all() and totals.quantity.equals(totals.distribution),
        "Both partitions must allocate the same nonempty class totals",
    )
    require(d.groupby(["partition", "client"])["count"].sum().gt(0).all(), "Empty training client")
    vmax = int(d["count"].max())
    cmap = LinearSegmentedColormap.from_list("client_counts", look.colors)
    width = max(3.4, 0.36 * len(labels))
    height = max(2.45, 0.42 * len(clients))
    fig, axes = panels(2, 2, (width, height), look)
    stats = {
        "clients": clients,
        "labels": labels,
        "shared_max": vmax,
        "class_totals": totals.quantity.reindex(labels).tolist(),
        "counts": {},
    }
    for ax, name in zip(axes, ("quantity", "distribution")):
        data = d[d.partition == name].pivot(index="client", columns="label", values="count")
        counts = data.loc[clients, labels].to_numpy(dtype=int)
        stats["counts"][name] = counts.tolist()
        ax.imshow(counts, cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
        for (i, j), v in np.ndenumerate(counts):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                fontsize="x-small",
                color=cell_text(cmap(v / vmax)),
            )
        ax.set(
            xticks=range(len(labels)),
            xticklabels=labels,
            yticks=range(len(clients)),
            yticklabels=clients,
            xlabel="Label",
            ylabel="Client ID",
        )
        ax.tick_params(axis="y", labelrotation=90)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    return (
        fig,
        (
            "同一训练集的数量型标签偏斜（左）和分布型标签偏斜（右）。行表示客户端，列表示标签。"
            "格内为实际样本数，零表示该客户端缺少该类，两个面板共用同一色阶。"
        ),
        stats,
    )


def plot_aggregation(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Average local accuracies equally and use measured global predictions after aggregation."""
    d = validate(frame, "stage method client label correct# test_n#", "stage method client label")
    integers(d.correct)
    integers(d.test_n, 1)
    require(d.correct.le(d.test_n).all(), "Class hits exceed test support")
    require(set(d.stage) == {"before", "after"}, "Expected before and after aggregation")
    names = ordered(d, "method")
    labels = ordered(d, "label")
    require(len(names) == 2 and 2 <= len(labels) <= 24, "Compare two methods across 2–24 labels")
    before, after = d[d.stage == "before"], d[d.stage == "after"]
    require(
        before.client.nunique() >= 2 and "global" not in set(before.client),
        "Need two or more distinct local models",
    )
    require(set(after.client) == {"global"}, "Use a measured global row per method and label")
    for stage in (before, after):
        complete(stage, "method client label")
        constant(stage, "client label", "test_n")
        require(
            set(stage.method) == set(names) and set(stage.label) == set(labels),
            "Missing a method or class in an aggregation stage",
        )
    fig, axes = panels(2, 2, (max(3.56, 0.32 * len(labels)), 2.67), look)
    stats = {"labels": labels, "clients": ordered(before, "client"), "before": {}, "after": {}}
    x = np.arange(len(labels))
    for stage, ax in zip(("before", "after"), axes):
        for j, name in enumerate(names):
            block = d[(d.stage == stage) & (d.method == name)]
            v = (block.correct / block.test_n).groupby(block.label).mean().reindex(labels) * 100
            stats[stage][name] = v.tolist()
            ax.bar(x + (j - 0.5) * 0.37, v, width=0.37, color=look.color(j), label=name)
        ax.set(
            xticks=x,
            xticklabels=labels,
            xlabel="Class",
            ylabel="Per-class accuracy (%)",
            ylim=(0, min(115, max(max(v) for v in stats[stage].values()) * 1.22 + 2)),
        )
        ax.set_title(f"{stage.title()} model aggregation", pad=3)
        legend(ax, loc="best")
    return (
        fig,
        (
            "在相同初始化与客户端划分下比较两种更新方法。左图为一次本地训练后各客户端模型逐类准确率的等权均值，"
            "右图为聚合后全局模型的实测逐类准确率。评估集每类都必须有样本。"
        ),
        stats,
    )
