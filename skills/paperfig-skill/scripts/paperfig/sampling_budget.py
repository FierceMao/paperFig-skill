"""Do not conflate a resampling parameter with the size or composition of training."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .layout import log_ticks
from .neighborhood import BOOTSTRAPS, CLASSIFIERS, METRICS, SEED
from .panels import complete, stroke
from .style import Look

SWEEPS = {
    "gamma": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    "ratio": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
}
BUDGETS = ("1/128", "1/64", "1/32", "1/16", "1/8", "1/4", "1/2", "3/4", "1")
SHARES = (2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95)


def rbu_summary(frame: pd.DataFrame) -> dict:
    """Average outer folds within each dataset before bootstrapping datasets."""
    d = validate(frame, "dataset classifier fold sweep setting# metric value#")
    unit(d.value)
    require(
        set(d.classifier) == set(CLASSIFIERS) and set(d.metric) == set(METRICS),
        "RBU uses four classifiers and five metrics",
    )
    require(set(d.sweep) == set(SWEEPS), "Supply separate gamma and ratio sweeps")
    datasets = sorted(d.dataset.unique())
    require(len(datasets) >= 2 and d.fold.nunique() == 10, "Need >=2 datasets with ten outer folds")
    audit = {"datasets": datasets, "folds": 10, "seed": SEED, "bootstrap": BOOTSTRAPS, "panels": {}}
    rng = np.random.default_rng(SEED)
    for name, x in SWEEPS.items():
        sub = d[d.sweep == name]
        require(set(sub.setting) == set(x), f"Unexpected {name} grid")
        require(
            sorted(sub.dataset.unique()) == datasets
            and sub.fold.nunique() == 10
            and set(sub.classifier) == set(CLASSIFIERS)
            and set(sub.metric) == set(METRICS),
            "Pair datasets, folds, metrics and classifiers across both sweeps",
        )
        complete(sub, "dataset classifier fold metric setting")
        table = sub.groupby(["metric", "classifier", "dataset", "setting"]).value.mean().unstack()
        by_metric = {}
        for metric in METRICS:
            by_classifier = {}
            for classifier in CLASSIFIERS:
                values = table.loc[(metric, classifier)].loc[datasets, list(x)].to_numpy()
                draws = rng.integers(len(datasets), size=(BOOTSTRAPS, len(datasets)))
                means = values[draws].mean(axis=1)
                low, high = np.percentile(means, [2.5, 97.5], axis=0)
                by_classifier[classifier] = {
                    "x": list(x),
                    "mean": values.mean(axis=0).tolist(),
                    "lower": low.tolist(),
                    "upper": high.tolist(),
                    "dataset_means": values.tolist(),
                }
            by_metric[metric] = by_classifier
        audit["panels"][name] = by_metric
    return audit


def plot_rbu_sweep(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Reproduce the two 5-by-4 parameter grids with separate experimental axes."""
    stats = rbu_summary(frame)
    fig, axes = plt.subplots(5, 8, figsize=(14.8, 7.8), layout="constrained", sharey=True)
    for half, sweep in enumerate(SWEEPS):
        for i, metric in enumerate(METRICS):
            style = stroke(look, i, metric, marker="")
            for j, classifier in enumerate(CLASSIFIERS):
                ax = axes[i, half * 4 + j]
                values = stats["panels"][sweep][metric][classifier]
                x = values["x"]
                ax.fill_between(
                    x,
                    values["lower"],
                    values["upper"],
                    color=style["color"],
                    alpha=look.spec["band_alpha"],
                    linewidth=0,
                )
                ax.plot(x, values["mean"], lw=1, **style)
                ax.set_title(classifier, fontsize=7.5, pad=2)
                ax.spines[["right", "top"]].set_visible(False)
                if sweep == "gamma":
                    ax.set_xscale("log")
                    log_ticks(ax.xaxis)
                    ax.set_xticks([0.01, 1, 100])
                else:
                    ax.set_xticks([0, 0.5, 1])
                ax.tick_params(labelsize=7, length=1.8, pad=2, labelbottom=i == 4, labelleft=j == 0)
                if i == 4:
                    ax.set_xlabel("γ" if half == 0 else "ratio", fontsize=8, labelpad=1)
                if j == 0:
                    ax.set_ylabel(metric, fontsize=7.5, labelpad=1)
    return (
        fig,
        (
            f"左半改变核宽度，右半改变欠采样比例，均为 {len(stats['datasets'])} 个数据集的等权均值。"
            "每格先按数据集平均 5×2 外层折次，阴影为按数据集自助抽样 1000 次的逐点 95% 区间。"
            "两次扫描各自在训练折内部选择另一个参数，不是联合网格，也不应按测试结果重新选参。"
        ),
        stats,
    )


def prior_summary(frame: pd.DataFrame) -> dict:
    """Retain all thirteen observed class shares even where Fig. 4 stops at 80%."""
    d = validate(frame, "budget minority_pct# natural_pct# error_pct# auc#", "budget minority_pct")
    unit(d.auc)
    require(d.error_pct.between(0, 100).all(), "Error rates must be percentages")
    require(
        d.natural_pct.nunique() == 1 and d.natural_pct.between(0, 50, inclusive="neither").all(),
        "One natural minority percentage below 50 is required",
    )
    natural = float(d.natural_pct.iloc[0])
    require(
        natural not in SHARES and set(d.minority_pct) == {*SHARES, natural},
        "Use twelve fixed minority percentages and one distinct natural percentage",
    )
    require(set(d.budget) == set(BUDGETS), "Supply all nine budget fractions as labels")
    complete(d, "budget minority_pct")
    x = sorted(d.minority_pct.unique().tolist())
    series = {}
    for budget in BUDGETS:
        row = d[d.budget == budget].sort_values("minority_pct")
        series[budget] = {
            "error_pct": row.error_pct.tolist(),
            "auc": row.auc.tolist(),
            "min_error_at": row.loc[row.error_pct.eq(row.error_pct.min()), "minority_pct"].tolist(),
            "max_auc_at": row.loc[row.auc.eq(row.auc.max()), "minority_pct"].tolist(),
        }
    return {
        "natural_pct": natural,
        "minority_pct": x,
        "curves": series,
        "error_omitted_pct": [v for v in x if v > 80],
        "error_guide": series["3/4"]["error_pct"][x.index(10)],
        "auc_guides": [series[b]["auc"][x.index(p)] for b, p in (("1/128", 80), ("1/8", 70))],
    }


def plot_budget_prior(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep the original figure-specific ranges, natural prior and budget labels."""
    stats = prior_summary(frame)
    x = np.asarray(stats["minority_pct"])
    fig, axes = plt.subplots(2, 1, figsize=(6.15, 6.89), layout="constrained")
    for row, key in enumerate(("error_pct", "auc")):
        ax = axes[row]
        mask = x <= (80 if row == 0 else 95)
        xx = x[mask]
        for j, budget in enumerate(BUDGETS):
            style = stroke(look, j, budget, marker="s")
            yy = np.asarray(stats["curves"][budget][key])[mask]
            ax.plot(xx, yy, lw=0.77, ms=2.2, label=budget, **style)
        ax.axvline(
            stats["natural_pct"], linestyle=(0, (2.5, 2.5)), color=look.spec["muted"], lw=0.85
        )
        if row == 0:
            ax.hlines(stats["error_guide"], x[0], 47, color=look.spec["ink"], lw=0.83, ls="--")
        else:
            for value in stats["auc_guides"]:
                ax.hlines(value, x[0], x[-1], color=look.spec["ink"], lw=0.83, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(
            xlabel="% Minority Examples in Training Set",
            ylabel=("Error Rate (%)", "AUC")[row],
            xlim=(0, 85 if row == 0 else 100),
        )
        ax.set_xticks(np.arange(0, 90 if row == 0 else 101, 10))
        ax.margins(y=0.18)
        ax.annotate(
            "Natural",
            xy=(stats["natural_pct"], 0.94 if row == 0 else 0.07),
            xycoords=("data", "axes fraction"),
            xytext=(18, 0),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-|>", "color": look.spec["ink"], "lw": 0.63},
            fontsize="small",
            va="center",
        )
        # Label the actual budget extremes, not the two best curves by height.
        for budget, point, dy in (
            ("1/128", 40, 14 if row == 0 else -14),
            ("1", 50, -14 if row == 0 else 14),
        ):
            y = stats["curves"][budget][key][stats["minority_pct"].index(point)]
            ax.annotate(
                budget,
                xy=(point, y),
                xytext=(14, dy),
                textcoords="offset points",
                arrowprops={"arrowstyle": "-|>", "lw": 0.57, "color": look.spec["ink"]},
                fontsize="small",
                va="center",
            )
    axes[0].legend(
        loc="center left",
        bbox_to_anchor=(1.005, 0.5),
        frameon=True,
        fontsize="small",
        fancybox=False,
        handlelength=1.5,
    )
    return (
        fig,
        (
            "九条曲线为可用训练预算的不同分数，横轴为训练少数类百分比，竖线为自然占比。"
            "上图为错误率（%），按原图显示至 80%，审计保留 90% 与 95% 的值。"
            "下图为 AUC。横虚线依次锚定预算 3/4 在 10% 的错误率、预算 1/128 在 80% "
            "和预算 1/8 在 70% 的 AUC。参考线只用于对照，不表示最优或显著。"
        ),
        stats,
    )
