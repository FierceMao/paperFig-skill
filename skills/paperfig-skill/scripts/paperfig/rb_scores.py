"""Descriptive RB-CCR panels with a paired five-by-two-fold design."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import complete, stroke
from .style import Look

CLASSIFIERS = "CART KNN L-SVM R-SVM P-SVM LR NB R-MLP L-MLP".split()
ENERGY_ROWS = CLASSIFIERS[:7] + ["L-MLP", "R-MLP"]
METRICS = "Precision Recall Specificity AUC F-measure G-mean".split()
METHODS = "None SMOTE Bord NCL SMOTE+TL SMOTE+EN RB-CCR".split()
LEVELS = [0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]


def checked(frame: pd.DataFrame, setting: str) -> pd.DataFrame:
    """Check a complete experiment and preserve decimal-to-float round-tripping."""
    require("value" in frame, "Missing value column")
    d = validate(
        frame, "dataset fold# classifier metric " + ("method" if setting == "method" else "energy#")
    )
    d["value"] = d.value.astype(float)
    unit(d.value)
    require(set(d.fold) == set(range(10)), "Use the ten split IDs 0–9 of five two-fold repeats")
    require(set(d.classifier) == set(CLASSIFIERS), "Expected all nine RB-CCR classifiers")
    require(set(d.metric) == set(METRICS), "Expected six metrics including hard-label AUC")
    domain = METHODS if setting == "method" else LEVELS
    require(set(d[setting]) == set(domain), f"Expected {setting} values: {domain}")
    complete(d, "dataset fold classifier metric " + setting)
    require(d.dataset.nunique() >= 2, "At least two matched datasets required")
    return d


def metric_errors(d: pd.DataFrame, setting: str) -> dict[str, float]:
    """Verify identities implied by a shared binary confusion matrix and hard labels."""
    wide = d.pivot(
        index=["dataset", "classifier", "fold", setting], columns="metric", values="value"
    )
    p, r, s = wide.Precision, wide.Recall, wide.Specificity
    expected = {
        "AUC": (r + s) / 2,
        "F-measure": (2 * p * r / (p + r)).fillna(0),
        "G-mean": np.sqrt(r * s),
    }
    errors = {key: float((wide[key] - v).abs().max()) for key, v in expected.items()}
    require(
        max(errors.values()) <= 1e-10,
        "Inconsistent metrics; AUC must be from hard predictions, not probabilities. Use unrounded fold scores.",
    )
    return errors


def average_ranks(d: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the authors' NumPy means in file order, then rank within datasets."""
    keys = ["classifier", "metric", "dataset", "method"]
    # A different summation order can break nearly equal scores in Table 5.
    rows = d.sort_values(keys, kind="stable")
    idx = pd.MultiIndex.from_frame(rows[keys].drop_duplicates())
    values = rows.value.to_numpy(dtype=float).reshape(len(idx), 10).mean(axis=1)
    table = pd.Series(values, index=idx).unstack()[METHODS]
    ranks = table.rank(axis=1, ascending=False, method="average")
    return (
        ranks.groupby(level=["classifier", "metric"])
        .mean()
        .reindex(pd.MultiIndex.from_product([CLASSIFIERS, METRICS], names=["classifier", "metric"]))
    )


def plot_radar(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display six profiles on the seven-method rank scale of Figure 8."""
    data = checked(frame, "method")
    errors = metric_errors(data, "method")
    ranks = average_ranks(data)
    order = METRICS[1:] + METRICS[:1]
    angles = np.linspace(0, 2 * np.pi, 7)
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 11.1), subplot_kw={"projection": "polar"})
    fig.subplots_adjust(left=0.048, right=0.952, bottom=0.083, top=0.94, wspace=0.46, hspace=0.56)
    for ax, clf in zip(axes.flat, CLASSIFIERS):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1], [""] * 6)
        for angle, metric, tilt in zip(angles[:-1], order, [0, -60, 60, 0, -60, 60]):
            ax.text(
                angle,
                8.53,
                metric,
                fontsize="medium",
                ha="center",
                va="center",
                rotation=tilt,
                clip_on=False,
            )
        ax.tick_params(axis="x", pad=7, length=0)
        ax.set_ylim(0, 7)
        ax.set_yticks(
            range(1, 8),
            labels=[str(8 - j) for j in range(1, 8)],
            fontsize="x-small",
            color=look.spec["muted"],
        )
        ax.set_rlabel_position(30)
        ax.tick_params(axis="y", length=0)
        ax.spines["polar"].set_visible(False)
        ax.grid(look.spec["grid"])
        if look.spec["grid"]:
            ax.grid(True, color="#a9a9a9", linestyle=":", linewidth=0.68)
        ax.set_title(clf, y=1.25, pad=2)
        for j, m in enumerate(METHODS[1:]):
            values = ranks.loc[clf, m].loc[order].to_numpy()
            style = stroke(look, j, m, marker="")
            style.setdefault("linewidth", look.spec["line_width"] * (1.5 if m == "RB-CCR" else 1))
            if look.source_colors(kind) and m != "RB-CCR":
                style["alpha"] = 0.4
            ax.plot(angles, 8 - np.r_[values, values[0]], label=m, **style)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=6,
        loc="lower center",
        frameon=False,
        fontsize="small",
        columnspacing=1.0,
        handlelength=2,
        handletextpad=0.45,
        bbox_to_anchor=(0.5, 0.007),
    )
    return (
        fig,
        (
            "每个数据集先对 5 次二折的 10 个分数取均值，再在同一分类器和指标内对 7 种方法降序排名，并列取中秩。"
            "跨数据集等权平均，越靠外排名越好。未采样基线参与排名但不画线。AUC 使用硬预测，不是概率排序 AUC。"
        ),
        {
            "datasets": data.dataset.nunique(),
            "ranking_pool": METHODS,
            "drawn": METHODS[1:],
            "metric_errors": errors,
            "ranks": {c: ranks.loc[c].to_dict(orient="index") for c in CLASSIFIERS},
        },
    )


def energy_means(data: pd.DataFrame) -> pd.DataFrame:
    """Return energy profiles in the published panel order, with equal split counts."""
    means = data.groupby(["classifier", "metric", "energy"]).value.mean().unstack()
    return means.loc[pd.MultiIndex.from_product([ENERGY_ROWS, METRICS]), LEVELS]


def plot_energy(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use equally spaced categorical energy settings and a common scale per metric."""
    data = checked(frame, "energy")
    errors = metric_errors(data, "energy")
    means = energy_means(data)
    fig, axes = plt.subplots(
        9, 6, sharex=True, sharey="col", figsize=(13.4, 12.7), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.034)
    for i, clf in enumerate(ENERGY_ROWS):
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            y = means.loc[(clf, metric)].to_numpy()
            style = stroke(look, j, metric, marker="o")
            ax.plot(range(len(LEVELS)), y, **style)
            ax.set_title(f"{clf}, {metric}", pad=3, fontsize="small")
            ax.tick_params(length=2, labelsize="x-small", pad=2, labelleft=True)
            ax.margins(x=0.06, y=0.06)
            ax.locator_params(axis="y", nbins=3)
            if i == 8:
                ax.set_xticks(range(8), [str(e) for e in LEVELS], rotation=60, ha="right")
                ax.set_xlabel("Energy", fontsize="small")
            if j == 0:
                ax.set_ylabel("Score", fontsize="small")
    return (
        fig,
        (
            "行是分类器，列是评价指标，每点为各数据集 5 次二折得分的等权均值。同列共享纵轴。"
            "能量按实验档位等距排列，并非线性或对数距离。AUC 由硬预测计算；不将相关的折视为独立重复。"
        ),
        {
            "datasets": data.dataset.nunique(),
            "energy": LEVELS,
            "metric_errors": errors,
            "means": {c: {m: means.loc[(c, m)].tolist() for m in METRICS} for c in ENERGY_ROWS},
        },
    )
