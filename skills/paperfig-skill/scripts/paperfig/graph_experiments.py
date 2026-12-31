"""Training-set conflict probes and class-margin ablations in graph learning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import complete, constant, legend, ordered, panels, stroke
from .style import Look

MARGIN_METHODS = ["Balancedsoft.", "TAM (only minor)", "TAM"]
LEVELS = {"High": slice(97, 100), "Middle": slice(48, 51), "Low": slice(0, 3)}


def conflict_groups(block: pd.DataFrame) -> dict:
    """Select three shared splits per regime; resolve ties by textual split ID."""
    complete(block, "method partition")
    constant(block, "partition", "conflict")
    ordered_rows = block.drop_duplicates("partition").sort_values(["conflict", "partition"])
    require(len(ordered_rows) == 100, "ReNode needs 100 candidate training sets per graph")
    require(ordered_rows.conflict.nunique() >= 3, "Need distinct topology conflict levels")
    groups = {key: ordered_rows.iloc[idx] for key, idx in LEVELS.items()}
    centers = [float(sub.conflict.mean()) for sub in groups.values()]
    require(centers[0] > centers[1] > centers[2], "Indistinguishable conflict groups")
    return groups


def plot_topology(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use the same three high-, central- and low-conflict splits for each GNN."""
    d = validate(frame, "dataset method partition conflict# weighted_f1#")
    unit(d.weighted_f1)
    require(d.conflict.ge(0).all(), "Negative influence conflict")
    datasets, methods = ordered(d, "dataset"), ordered(d, "method")
    require(2 <= len(methods) <= 6, "Compare 2–6 GNNs")
    fig, axes = panels(len(datasets), 3, (3.18, 2.55), look, grid=True)
    stats = {"graphs": {}, "ranks_1_based": [98, 99, 100, 49, 50, 51, 1, 2, 3]}
    for ax, name in zip(axes, datasets):
        block = d[d.dataset == name]
        require(set(block.method) == set(methods), f"Missing GNN for {name}")
        groups = conflict_groups(block)
        selected = {
            level: {"partitions": sub.partition.tolist(), "conflict": sub.conflict.tolist()}
            for level, sub in groups.items()
        }
        record = {"selected": selected, "weighted_f1_pct": {}}
        x = np.arange(3)
        for j, method in enumerate(methods):
            v = block[block.method == method].set_index("partition").weighted_f1
            scores = np.array([v.loc[sub.partition].to_numpy() for sub in groups.values()]) * 100
            avg, sd = scores.mean(axis=1), scores.std(axis=1, ddof=1)
            record["weighted_f1_pct"][method] = {"mean": avg.tolist(), "sd": sd.tolist()}
            style = stroke(look, j, method, marker="o")
            ax.fill_between(
                x, avg - sd, avg + sd, color=style["color"], alpha=look.spec["band_alpha"]
            )
            ax.plot(x, avg, **style, ms=3.4, lw=0.95, label=method)
        stats["graphs"][name] = record
        ax.set(xticks=x, xticklabels=list(LEVELS), xlabel=name, ylabel="Weighted F1 (%)")
        legend(ax, loc="best")
    return (
        fig,
        (
            "各图使用相同标注预算。每个数据集从 100 个训练集按整体冲突值选出高、中、低三组，"
            "每组 3 个划分，按划分等权显示测试集加权 F1 的均值与样本标准差。"
        ),
        stats,
    )


def plot_margin(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare minority-only and all-class margin adjustments with a shared reference."""
    d = validate(frame, "dataset rho# method repeat bacc# f1#")
    unit(d.bacc)
    unit(d.f1)
    require(d.rho.gt(1).all(), "rho must be greater than 1")
    require(set(d.method) == set(MARGIN_METHODS), f"Expected {MARGIN_METHODS}")
    datasets = ordered(d, "dataset")
    constant(d, "dataset", "rho")
    fig, axes = panels(len(datasets), 2, (3.64, 2.94), look)
    stats = {"graphs": {}, "metrics": ["bacc", "f1"]}
    x = np.arange(2)
    for ax, name in zip(axes, datasets):
        block = d[d.dataset == name]
        complete(block, "method repeat")
        n = block.repeat.nunique()
        require(n == 10, "Use ten matched repetitions for each graph")
        rho = float(block.rho.iloc[0])
        record = {"rho": rho, "n": n, "scores_pct": {}}
        lo, hi = [], []
        for j, method in enumerate(MARGIN_METHODS):
            scores = block.loc[block.method == method, ["bacc", "f1"]].to_numpy() * 100
            avg, se = scores.mean(axis=0), scores.std(axis=0, ddof=1) / np.sqrt(n)
            lo.extend(avg - se)
            hi.extend(avg + se)
            record["scores_pct"][method] = {"mean": avg.tolist(), "se": se.tolist()}
            ax.bar(
                x + (j - 1) * 0.29,
                avg,
                0.29,
                color=look.color(j),
                label=method,
                yerr=se,
                error_kw={"elinewidth": 0.72, "ecolor": look.spec["ink"]},
            )
        stats["graphs"][name] = record
        step = max(max(hi) - min(lo), 0.25)
        ax.set(
            xticks=x,
            xticklabels=["bAcc. (%)", "F1-score (%)"],
            ylim=(max(0, min(lo) - 0.14 * step), max(hi) + 0.48 * step),
            xlabel=f"{name} (ρ={rho:g})",
        )
        legend(ax, loc="upper right")
    return (
        fig,
        (
            "比较平衡 Softmax、仅对少数类施加间隔以及对所有类别施加间隔。"
            "每个面板为 10 次配对重复的均值与标准误，纵轴局部放大；F1 沿用输入的平均口径。"
        ),
        stats,
    )
