"""Item exposure, popularity drift and top-list overlap from recommendation logs."""

from __future__ import annotations

from bisect import bisect_left
from itertools import accumulate

import numpy as np
import pandas as pd
from scipy.special import rel_entr

from .data import require, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

CUTOFFS = (10, 20, 30, 40, 50)


def stage_divergence(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use base-two JS divergence, not scipy's square-root distance."""
    values = np.asarray(counts, dtype=float)
    require(values.ndim == 2 and values.shape[0] == 10, "Need ten chronological stages")
    require(np.isfinite(values).all() and (values >= 0).all(), "Invalid interaction counts")
    sizes = values.sum(axis=1, keepdims=True)
    require((sizes > 0).all(), "Empty time stage")
    p = values / sizes
    result = []
    for left, right in ((p[:-1], p[1:]), (p[:1], p[:-1])):
        mid = (left + right) * 0.5
        js = (rel_entr(left, mid) + rel_entr(right, mid)).sum(axis=1) / (2 * np.log(2))
        result.append(np.clip(js, 0, 1))
    return result[0], result[1]


def plot_item_drift(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare consecutive windows and fixed-origin drift over the same item IDs."""
    d = validate(frame, "dataset stage# item interactions#")
    integers(d.interactions)
    names = ordered(d, "dataset")
    require(
        len(names) == 3 and set(d.stage) == set(range(1, 11)), "Use three datasets, stages 1–10"
    )
    fig, axes = panels(2, 2, (3.55, 2.96), look, grid=True)
    stats = {"log_base": 2, "t": list(range(1, 10)), "datasets": {}}
    for i, name in enumerate(names):
        block = d[d.dataset == name]
        complete(block, "stage item")
        table = block.pivot(index="stage", columns="item", values="interactions").sort_index()
        adjacent, origin = stage_divergence(table.to_numpy())
        stats["datasets"][name] = {
            "adjacent": adjacent.tolist(),
            "origin": origin.tolist(),
            "interactions": table.sum(axis=1).tolist(),
            "items": table.shape[1],
        }
        for ax, values in zip(axes, (adjacent, origin)):
            ax.plot(
                stats["t"], values, label=name, lw=1.12, ms=4, **stroke(look, i, name, marker="o")
            )
    for j, ax in enumerate(axes):
        ax.set(
            xticks=stats["t"],
            ylabel="DP",
            xlabel="Stage t\n" + ("(a)  DP(t, t + 1)", "(b)  DP(1, t)")[j],
        )
        legend(ax, loc=("upper left", "lower right")[j], fontsize="small")
    return (
        fig,
        (
            "按交互时间划分十个等时长阶段，各阶段的物品交互次数分别归一化。左图比较相邻阶段，"
            "右图将第一阶段与第 1 至第 9 阶段分别比较。纵轴为以 2 为底的 Jensen–Shannon 散度，"
            "不是其平方根。第十阶段只作为左图最后的比较对象。"
        ),
        stats,
    )


def popularity_groups(table: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Take nine nearest attainable cumulative cuts, without splitting an item."""
    ordered_items = table.drop_duplicates("item").sort_values(
        ["train_n", "item"], ascending=[False, True]
    )
    n = len(ordered_items)
    require(n >= 10, "Need at least ten training items")
    freq = [int(value) for value in ordered_items.train_n]
    total = sum(freq)
    cumulative = list(accumulate(10 * value for value in freq))
    cuts = [0]
    for j in range(1, 10):
        # Each remaining group must have at least one item; ties choose the earlier cut.
        target = j * total
        idx = bisect_left(cumulative, target) + 1
        lo, hi = cuts[-1] + 1, n - (10 - j)
        candidates = [max(lo, min(hi, p)) for p in (idx - 1, idx)]
        cuts.append(min(candidates, key=lambda p: (abs(cumulative[p - 1] - target), p)))
    cuts.append(n)
    group = np.repeat(np.arange(10), np.diff(cuts))
    assignment = pd.Series(group, index=ordered_items.item)
    mass = np.bincount(group, weights=freq) / total
    return assignment, {
        "items_per_group": np.diff(cuts).tolist(),
        "cut_ranks": cuts[1:-1],
        "ties_at_cut": [bool(freq[i - 1] == freq[i]) for i in cuts[1:-1]],
        "training_mass": mass.tolist(),
        "max_abs_deviation": float(np.max(abs(mass - 0.1))),
    }


def plot_recommendation_rate(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Measure per-group top-K recommendation shares and their between-group SD."""
    d = validate(frame, "dataset method item train_n# recommended#")
    integers(d.train_n, 1)
    integers(d.recommended)
    constant(d, "dataset item", "train_n")
    names, methods = ordered(d, "dataset"), ordered(d, "method")
    require(
        len(names) == 3 and len(methods) == 3 and "Training" not in methods,
        "Use three datasets and three methods; Training is computed",
    )
    fig, axes = panels(4, 2, (3.76, 3.11), look, grid=True)
    groups = np.arange(1, 11)
    stats = {"sd_ddof": 0, "datasets": {}}
    std = []
    for i, (ax, name) in enumerate(zip(axes, names)):
        data = d[d.dataset == name]
        complete(data, "method item")
        require(set(data.method) == set(methods), "Missing recommender")
        totals = data.groupby("method").recommended.sum()
        require(
            totals.min() > 0 and totals.nunique() == 1,
            "Match nonzero recommendation budgets within each dataset",
        )
        assignment, report = popularity_groups(data)
        report["slots"] = int(totals.iloc[0])
        report["rates"], report["sd"] = {}, {}
        baseline = stroke(look, 0, "Training", marker="o", line="-.")
        ax.plot(groups, report["training_mass"], label="Training", lw=1, ms=3.2, **baseline)
        for j, method in enumerate(methods):
            sub = data[data.method == method]
            counts = np.bincount(sub.item.map(assignment), weights=sub.recommended, minlength=10)
            rr = counts / counts.sum()
            report["rates"][method] = rr.tolist()
            report["sd"][method] = float(rr.std(ddof=0))
            ax.plot(
                groups, rr, label=method, lw=1.06, ms=3.2, **stroke(look, j + 1, method, marker="o")
            )
        std.append([report["sd"][m] for m in methods])
        stats["datasets"][name] = report
        ax.set(
            xticks=groups[::2],
            ylabel="RR",
            xlabel=f"Group\n({chr(97 + i)})  {name}",
            ylim=(-0.01, None),
        )
        legend(
            ax,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncols=4,
            fontsize="x-small",
            columnspacing=0.72,
            handlelength=1.32,
        )
    bottom = axes[-1]
    for j, m in enumerate(methods):
        bottom.bar(
            np.arange(3) + (j - 1) * 0.244,
            np.array(std)[:, j],
            width=0.24,
            label=m,
            color=look.color(j + 4),
        )
    bottom.set(xticks=range(3), xticklabels=names, xlabel="Dataset\n(d)  std. dev.", ylim=(0, None))
    legend(bottom, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncols=3, fontsize="x-small")
    return (
        fig,
        (
            "前三栏按训练交互量从高频到低频划分十个物品组，虚线为各组实测训练交互占比。"
            "推荐率为各组占所有 Top-K 推荐位置的比例。最后一栏为十组推荐率的总体标准差，"
            "采用零起点，不是重复运行的误差线。整数物品无法精确等分时，实际分组偏差见审计文件。"
        ),
        stats,
    )


def topk_iou(d: pd.DataFrame) -> dict:
    """Use one common candidate protocol and average user-level IoU, not hits/K."""
    data = validate(d, "user method rank# item")
    integers(data["rank"], 1)
    complete(data, "method user rank")
    require(set(data["rank"]) == set(range(1, 51)), "Provide ranks 1 to 50 for each list")
    require(not data.duplicated(["user", "method", "item"]).any(), "Repeated item in list")
    methods = ordered(data, "method")
    require("ItemPop" in methods and 3 <= len(methods) <= 9, "Include ItemPop and 2–8 models")
    ordering = data.sort_values("rank")
    lists = ordering.groupby(["method", "user"], sort=False).item.agg(list).to_dict()
    users = ordered(data, "user")
    result = {}
    for method in methods:
        if method == "ItemPop":
            continue
        totals = np.zeros(len(CUTOFFS))
        for user in users:
            a, b = lists["ItemPop", user], lists[method, user]
            for i, k in enumerate(CUTOFFS):
                reference = set(a[:k])
                recommended = set(b[:k])
                totals[i] += len(recommended & reference) / len(recommended | reference)
        result[method] = (totals / len(users)).tolist()
    return {"users": len(users), "k": list(CUTOFFS), "mean_iou": result}


def plot_item_overlap(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw the DICE item-overlap panel for paired ranked lists."""
    stats = topk_iou(frame)
    fig, (ax,) = panels(1, 1, (4.46, 3.49), look)
    styles = [
        ("o", "-"),
        ("x", "-"),
        ("*", "-"),
        ("", "-."),
        ("d", "-"),
        ("*", "-"),
        ("v", "--"),
        ("s", ":"),
    ]
    for j, (name, values) in enumerate(stats["mean_iou"].items()):
        marker, line = styles[j]
        ax.plot(
            CUTOFFS,
            values,
            label=name,
            lw=1.22,
            ms=6.5 if j == 5 else 4.7,
            markerfacecolor="none" if j in (0, 4) else "auto",
            markeredgewidth=0.95,
            **stroke(look, j, name, marker=marker, line=line),
        )
    maximum = max(max(x) for x in stats["mean_iou"].values())
    ax.set(xticks=CUTOFFS, xlabel="TopK", ylabel="IOU", ylim=(-0.065, max(0.6, maximum * 1.13)))
    ax.tick_params(direction="in", right=True, top=True)
    legend(ax, loc="best", ncols=2, fontsize="small", columnspacing=0.9)
    return (
        fig,
        (
            f"针对相同的 {stats['users']} 个用户，分别截取各方法和热门基准 ItemPop 的前 10、20、30、40、50 项。"
            "逐用户计算两个物品集合的交并比，按用户等权平均。纵轴表示热门列表相似性，不等于推荐准确率。"
        ),
        stats,
    )
