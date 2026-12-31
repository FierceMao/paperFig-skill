"""Differentiate class-prior shift, subpopulation imbalance, and anomaly labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, unit, validate
from .layout import log_ticks
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look


def plot_anomaly(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Separate changes in supervision from changes in the actual contamination."""
    d = validate(
        frame, "dataset method regime labeled# repeat auroc#", "dataset method labeled repeat"
    )
    unit(d.auroc)
    constant(d, "method", "regime")
    rates = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
    require(
        set(d.regime) == {"none", "semi", "full"} and d.repeat.nunique() == 3,
        "Supply none, semi and full regimes, each with 3 repeats",
    )
    base = d[d.regime == "none"]
    require(
        base.labeled.eq(0).all() and base.method.nunique() == 1,
        "Pass one fixed unsupervised reference at labeled=0",
    )
    rest = d[d.regime != "none"]
    require(sorted(rest.labeled.unique()) == rates, "Use 1%, 5%, 10%, 25%, 50%, 75%, 100%")
    complete(base, "dataset repeat")
    complete(rest, "dataset method labeled repeat")
    require(
        set(base.dataset) == set(rest.dataset) and set(base["repeat"]) == set(rest["repeat"]),
        "Mismatched datasets or repetitions for the reference",
    )
    average = 100 * base.groupby("dataset").auroc.mean().mean()
    info = {
        "reference": str(base.method.iloc[0]),
        "reference_auroc_pct": float(average),
        "datasets": base.dataset.nunique(),
        "rates": rates,
        "means_pct": {},
    }
    fig, axes = panels(2, 2, (4.35, 3.55), look, True)
    for ax, group in zip(axes, ("semi", "full")):
        block = rest[rest.regime == group]
        means = (
            block.groupby(["method", "labeled", "dataset"])
            .auroc.mean()
            .groupby(level=[0, 1])
            .mean()
            * 100
        )
        for i, m in enumerate(ordered(block, "method")):
            scores = means.loc[m].reindex(rates).to_numpy()
            info["means_pct"][m] = scores.tolist()
            sty = stroke(look, i, m)
            ax.plot(np.arange(len(rates)), scores, label=m, **sty, mec=look.spec["ink"], mew=0.45)
        ax.axhline(average, ls="--", lw=0.9, color=look.spec["ink"], label=info["reference"])
        ax.set_xticks(range(len(rates)), [f"{v:.0%}" for v in rates])
        ax.set(
            xlabel="Labeled Anomalies",
            ylabel="AUCROC (%)",
            ylim=(max(0, min(50, 100 * d.auroc.min() - 10)), 102),
        )
        legend(ax, ncol=2, loc="lower right", fontsize="x-small", framealpha=0.78)
    return (
        fig,
        (
            f"左为半监督、右为监督方法。横轴为训练异常中已标注的比例。每个数据集先平均三次运行，"
            f"再对 {info['datasets']} 个数据集等权平均 ROC-AUC；虚线为固定无监督参照 {info['reference']}。"
        ),
        info,
    )


def plot_federated(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compute cosine similarity between class-composition vectors by round."""
    d = validate(frame, "dataset round# class estimate# actual#")
    integers(d["round"])
    require((d[["estimate", "actual"]] >= 0).all().all(), "Composition entries must be nonnegative")
    fig, (ax,) = panels(1, 1, (5.3, 3.4), look, True)
    info = {}
    minimum = 0.90
    for i, (name, block) in enumerate(d.groupby("dataset", sort=False)):
        complete(block, "round class")
        require(
            block["class"].nunique() >= 2 and block["round"].nunique() >= 2,
            "Missing classes or rounds",
        )
        a, b = [
            block.pivot(index="round", columns="class", values=c) for c in ("estimate", "actual")
        ]
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        require((norm > 0).all(), "Undefined cosine for zero class-count vectors")
        sim = np.clip((a.to_numpy() * b.to_numpy()).sum(axis=1) / norm, 0, 1)
        ax.plot(a.index, sim, label=name, **stroke(look, i, name, marker=""))
        minimum = min(minimum, float(sim.min()) - 0.01)
        info[name] = {"round": a.index.tolist(), "cosine": sim.tolist(), "mean": float(sim.mean())}
    ax.set(xlabel="Training Rounds", ylabel="Cosine Similarity", ylim=(max(0, minimum), 1.02))
    legend(ax, loc="lower left", frameon=False)
    return (
        fig,
        "各联邦训练轮次的估计全局类构成与对应真实向量之间的余弦相似度；不同数据集保留各自的终止轮次。",
        info,
    )


def plot_subgroups(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Contrast sample-weighted error and worst conditional group error."""
    d = validate(frame, "dataset dimension size# phase group errors# total#")
    integers(d.total, 1)
    integers(d.errors)
    require(
        (d.errors <= d.total).all() and d["size"].gt(0).all(), "Invalid error count or model size"
    )
    groups = list(d.groupby("dataset", sort=False))
    constant(d, "dataset", "dimension")
    fig, axes = panels(len(groups), 2, (3.93, 2.75), look)
    stats = {}
    for j, (dataset, block) in enumerate(groups):
        ax = axes[j]
        complete(block, "size phase group")
        require(
            set(block.phase) == {"train", "test"}
            and block.group.nunique() >= 2
            and block["size"].nunique() >= 2,
            "Use matching train/test group support and multiple model sizes",
        )
        constant(block, "phase group", "total")
        stats[dataset] = {}
        for phase in ("test", "train"):
            sub = block[block.phase == phase].copy()
            sub["error"] = sub.errors / sub.total
            grouped = sub.groupby("size")
            worst = grouped.error.max()
            mean = grouped.errors.sum() / grouped.total.sum()
            stats[dataset][phase] = {
                "size": mean.index.tolist(),
                "mean": mean.tolist(),
                "worst": worst.tolist(),
            }
            for t, (values, label) in enumerate([(worst, "worst-group"), (mean, "average")]):
                ax.plot(
                    values.index,
                    values,
                    label=f"{label} {phase}",
                    color=look.color(t),
                    lw=1.45 if phase == "test" else 0.78,
                    ls="--" if phase == "train" else "-",
                    alpha=0.75 if phase == "train" else 1,
                    marker="o" if phase == "test" else "",
                    ms=2.15,
                )
        ax.set(xscale="log", xlabel=block.dimension.iloc[0], ylabel="Error", ylim=(0, 1.02))
        log_ticks(ax.xaxis, dense=block["size"].max() / block["size"].min() < 20)
        ax.set_title(dataset)
    handles, labels = axes[0].get_legend_handles_labels()
    handles = [handles[i] for i in [0, 2, 1, 3]]
    axes[0].legend(
        handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(1.1, -0.25), frameon=True
    )
    return (
        fig,
        (
            "按训练和测试划分分别计算各属性组的错误率，取其中最大值为最差组错误；"
            "平均错误按各组样本数加权。横轴为对数模型规模，保留实际观测点。"
        ),
        stats,
    )


def plot_shift(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use supplied intervals; never infer a confidence level or continue timed-out KMM."""
    d = validate(frame, "alpha# n# method metric mean# low# high# runs#", "alpha n method metric")
    integers(d.runs, 1)
    integers(d.n, 1)
    require(
        (d.low <= d["mean"]).all() and (d.high >= d["mean"]).all(), "Interval excludes its estimate"
    )
    require(
        set(d.metric) == {"mse", "accuracy"} and set(d.alpha) == {0.1, 1.0, 10.0},
        "Use both metrics and three shifts",
    )
    sizes = [500, 1000, 2000, 4000, 8000, 16000, 32000]
    methods = ["BBSE-hard", "BBSE-soft", "KMM", "Unweighted"]
    require(set(d.method) == set(methods), "Unexpected BBSE method")
    require((d[d.metric == "mse"].low > 0).all(), "MSE interval must be positive for the log axis")
    acc = d[d.metric == "accuracy"]
    unit(acc.low)
    unit(acc.high)
    fig, axes = panels(6, 3, (3.41, 2.75), look)
    stats = {}
    for row, metric in enumerate(("mse", "accuracy")):
        for j, alpha in enumerate((0.1, 1.0, 10.0)):
            ax = axes[row * 3 + j]
            block = d[(d.alpha == alpha) & (d.metric == metric)]
            require(
                set(block.method) == set(methods[: 3 + row]), "Unexpected model/metric combination"
            )
            key = f"{alpha} {metric}"
            stats[key] = {}
            for i, m in enumerate(methods[: 3 + row]):
                sub = block[block.method == m].sort_values("n")
                expected = sizes[:5] if m == "KMM" else sizes
                require(sub.n.tolist() == expected, "Unexpected n grid; KMM stops at n=8000")
                require(sub.runs.eq(5 if m == "KMM" else 20).all(), "Use 5 KMM and 20 other runs")
                spec = stroke(look, i, m, marker="")
                x = np.arange(len(sub))
                ax.plot(x, sub["mean"], **spec, label=m, lw=look.spec["line_width"] * 0.78)
                ax.fill_between(
                    x,
                    sub.low.to_numpy(),
                    sub.high.to_numpy(),
                    color=spec["color"],
                    alpha=min(1.0, look.spec["band_alpha"] * 1.35),
                )
                stats[key][m] = sub[["n", "mean", "low", "high", "runs"]].to_dict("records")
            ax.axvline(4, color=look.spec["ink"], ls="--", lw=0.8, label="KMM timeout")
            if not row:
                ax.set_yscale("log")
                log_ticks(ax.yaxis)
            ax.set_xticks(range(7), sizes, fontsize="x-small")
            ax.set_title(
                ("Estimating error of w" if not row else "Target accuracy")
                + f" at α = {alpha:.1f}",
                pad=2,
            )
            ax.set(ylabel="Target accuracy" if row else "MSE", xlabel="n" if row else "")
            ax.tick_params(pad=1, length=2)
            legend(ax, loc="lower left" if not row else "lower right", fontsize="x-small")
    return (
        fig,
        (
            "三列为 Dirichlet 偏移强度。上排为类别先验比估计 MSE（对数轴），下排为校正后的目标域准确率。"
            "阴影直接使用输入的区间；KMM 仅到 n=8000，不外推。"
        ),
        stats,
    )
