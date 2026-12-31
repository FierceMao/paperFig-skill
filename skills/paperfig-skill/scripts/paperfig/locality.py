"""Rule coverage, adjudicated benchmark outcomes and pairwise diversity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

from .data import require, unit, validate
from .panels import complete, integers, legend, ordered, panels, stroke
from .style import Look, cell_text


def coverage_curves(frame: pd.DataFrame) -> dict:
    """Accumulate test cases and errors over training coverage within each tree."""
    d = validate(frame, "repeat rule train_correct# test_n# errors#", "repeat rule")
    for key in ("train_correct", "test_n", "errors"):
        integers(d[key])
    require((d.errors <= d.test_n).all(), "Errors exceed test support")
    require(d.repeat.nunique() == 5, "Supply the five independent runs in the ICML design")
    sizes = np.unique(np.r_[0, d.train_correct.to_numpy()])
    require(len(sizes) > 1, "No nonzero training coverage")
    cases, errors, rates = [], [], []
    for name, block in d.groupby("repeat", sort=False):
        totals = block.groupby("train_correct")[["test_n", "errors"]].sum()
        # A gap in the threshold grid adds no leaves, not an invented observation.
        n, e = totals.reindex(sizes, fill_value=0).cumsum().to_numpy(float).T
        require(e[-1] > 0, f"Run {name} has no test error; the error share is undefined")
        cases.append(n / n[-1])
        errors.append(e / e[-1])
        rates.append(np.divide(e, n, out=np.full_like(n, np.nan), where=n > 0))
    # Compare the same five runs throughout; omit the undefined initial rate.
    valid = np.isfinite(rates).all(axis=0)
    return {
        "coverage": sizes.astype(int).tolist(),
        "case_pct": (100 * np.mean(cases, axis=0)).tolist(),
        "error_pct": (100 * np.mean(errors, axis=0)).tolist(),
        "rate_pct": [
            float(v * 100) if ok else None for v, ok in zip(np.mean(rates, axis=0), valid)
        ],
        "runs_with_test_cases": np.isfinite(rates).sum(axis=0).tolist(),
    }


def plot_coverage(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Match Weiss's cumulative low-coverage diagnostic and its three denominators."""
    info = coverage_curves(frame)
    fig, (ax,) = panels(1, 1, (5.35, 3.14), look)
    for i, (key, label, line) in enumerate(
        [
            ("case_pct", "Total Cases (cum %)", "-"),
            ("error_pct", "Errors (cum %)", "--"),
            ("rate_pct", "Error Rate (cum %)", ":"),
        ]
    ):
        values = np.asarray(info[key], dtype=float)
        ax.plot(
            info["coverage"],
            values,
            label=label,
            lw=0.92,
            **stroke(look, i, label, marker="", line=line),
        )
    ax.tick_params(top=True, right=True, direction="in")
    ax.set(xlabel="Coverage", ylabel="Percentage", xlim=(0, max(info["coverage"])), ylim=(0, 100))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    legend(ax, loc="center right", frameon=False, markerfirst=False)
    return (
        fig,
        (
            "按规则在训练集中正确分类的样本数从小到大累积。三线分别为覆盖的测试样本占比、"
            "覆盖的测试错误占比和已覆盖样本的错误率，先逐次计算再平均五次。尚未覆盖测试样本的错误率不画。"
        ),
        info,
    )


def plot_outcomes(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Count one explicit control-vs-baseline decision per classifier and dataset."""
    d = validate(frame, "dataset classifier control method outcome")
    complete(d, "dataset classifier method")
    require(
        d.control.nunique() == 1 and not (d.control == d.method).any(), "Use one distinct control"
    )
    outcomes = ("win", "tie", "loss")
    require(set(d.outcome) <= set(outcomes), "Use win, tie or loss from the control perspective")
    names = ordered(d, "method")
    groups = list(d.groupby("classifier", sort=False))
    require(1 <= len(groups) <= 4, "Use one to four classifiers")
    fig, axes = panels(len(groups), 4, (max(3.3, len(names) * 0.26), 2.54), look, True)
    n = d.dataset.nunique()
    stats = {"control": d.control.iloc[0], "datasets": n, "counts": {}}
    for j, (ax, (classifier, block)) in enumerate(zip(axes, groups)):
        counts = pd.crosstab(block.method, block.outcome).reindex(
            index=names, columns=outcomes, fill_value=0
        )
        stats["counts"][classifier] = counts.to_dict("index")
        bottom = np.zeros(len(names))
        for i, key in enumerate(outcomes):
            heights = counts[key].to_numpy()
            color = look.color(i)
            ax.bar(
                np.arange(len(names)),
                heights,
                bottom=bottom,
                width=0.56,
                color=color,
                label=key.title(),
                ec=look.spec["muted"],
                lw=0.35,
            )
            for x, (base, count) in enumerate(zip(bottom, heights)):
                if count and count / n >= 0.032:
                    ax.text(
                        x,
                        base + count / 2,
                        str(count),
                        ha="center",
                        va="center",
                        color=cell_text(to_rgba(color)),
                        fontsize="xx-small",
                    )
            bottom += heights
        ax.set_xticks(np.arange(len(names)), names, rotation=48, ha="right", fontsize="small")
        ax.set(xlabel=f"({chr(97 + j)}) {classifier}", ylabel="Number of Datasets", ylim=(0, n))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    return (
        fig,
        (
            f"各柱统计 {stats['control']} 对相应基线在 {n} 个共同数据集上的 AUC 胜、平、负次数，"
            "按分类器分面，判定规则见实验说明。平局取自已核实的输入记录，不代表自动通过等效性检验。"
        ),
        stats,
    )


def plot_diversity_plane(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show supplied, matched kappa and performance values without inferring pooling."""
    d = validate(frame, "dataset method point kappa# auc# gmean# f1#", "dataset method point")
    require(d.kappa.between(-1, 1).all(), "Kappa must lie in [-1, 1]")
    for col in ("auc", "gmean", "f1"):
        unit(d[col])
    methods = ordered(d, "method")
    groups = list(d.groupby("dataset", sort=False))
    require(
        1 <= len(groups) <= 4 and len(methods) <= 8, "Use 1–4 datasets and at most eight methods"
    )
    fig, axes = panels(3 * len(groups), 3, (3.14, 2.77), look, True)
    stats = {}
    x_min = min(-0.2, d.kappa.min() - 0.04)
    for j, (name, block) in enumerate(groups):
        require(set(block.method) == set(methods), "Missing method within a dataset")
        stats[name] = {}
        for col, (key, label) in enumerate(
            [("auc", "AUC"), ("gmean", "G-mean"), ("f1", "F-measure")]
        ):
            ax = axes[3 * j + col]
            for i, m in enumerate(methods):
                sample = block[block.method == m]
                style = stroke(look, i, m, marker=("d", "^", "o", "s", "D", "v", "o", "P")[i])
                open_symbol = i in (1, 2, 3, 4)
                ax.scatter(
                    sample.kappa,
                    sample[key],
                    edgecolor=style["color"],
                    facecolor="none" if open_symbol else style["color"],
                    marker=style["marker"],
                    s=look.spec["marker_size"] ** 2 * 0.5,
                    lw=0.65,
                    label=m,
                )
                if not col:
                    stats[name][m] = sample[["point", "kappa", "auc", "gmean", "f1"]].to_dict(
                        "records"
                    )
            ax.set(xlim=(x_min, 1.08), xlabel="Kappa", ylabel=label)
            ax.set_title(name)
            legend(ax, loc="lower right", fontsize="x-small")
    return (
        fig,
        (
            "每行一个数据集，同一观测点依次展示 Kappa 与 AUC、G-mean、F1。Kappa 越小表示"
            "超出机会水平的一致性越低；须同时核查单体性能，且同一成员参与的多个配对不独立。"
        ),
        stats,
    )
