"""Average ranks and their entropy, preserving the two levels of averaging."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
from scipy.stats import entropy

from .data import require, unit, validate
from .layout import legend
from .panels import frame_axes, integers, stroke
from .style import Look

METRICS = (
    "Precision@k",
    "Recall",
    "Precision",
    "Rrecall",
    "Rprecision",
    "F",
    "RF",
    "AUC_PR",
    "AUC_ROC",
    "R_AUC_PR",
    "R_AUC_ROC",
    "VUS_PR",
    "VUS_ROC",
)
FAMILIES = {"Threshold-based": METRICS[1:7], "AUC": METRICS[7:9], "Range and VUS": METRICS[9:]}


def _rank_entropy(values: pd.Series) -> float:
    """Count exact midranks as distinct outcomes and measure entropy in nats."""
    return float(entropy(values.value_counts().to_numpy()))


def entropy_summary(frame: pd.DataFrame) -> dict:
    """Mean over runs, rank within series, then weight the datasets equally."""
    d = validate(
        frame, "dataset series method metric run# value# focus#", "dataset series method metric run"
    )
    integers(d.run, 1)
    unit(d.value)
    require(
        2 <= d.dataset.nunique() and 2 <= d.method.nunique() <= 9,
        "Use multiple datasets and 2-9 methods",
    )
    require(
        d.focus.isin([0, 1]).all()
        and d.groupby("dataset").focus.nunique().eq(1).all()
        and d.loc[d.focus == 1, "dataset"].nunique() == 1,
        "Mark exactly one example dataset",
    )
    require(set(d.metric) == set(METRICS), "Use the 13 measures in VUS Figure 11")
    runs = d.run.nunique()
    require(set(d.run) == set(range(1, runs + 1)), "Use consecutive run IDs starting at 1")
    require(
        d.groupby("dataset").series.nunique().ge(2).all(),
        "Each dataset needs two or more distinct series",
    )
    combinations = d[["dataset", "series"]].drop_duplicates()
    require(
        len(d) == len(combinations) * d.method.nunique() * len(METRICS) * runs,
        "Every series needs every method, measure and run",
    )
    means = d.groupby(["dataset", "series", "metric", "method"], sort=False).value.mean()
    ranks = means.groupby(level=["dataset", "series", "metric"], sort=False).rank(ascending=False)
    grouped = ranks.groupby(level=["dataset", "method", "metric"], sort=False)
    benchmarks = {}
    for key, series in (("rank", grouped.mean()), ("entropy", grouped.apply(_rank_entropy))):
        table = series.unstack("metric").loc[:, list(METRICS)]
        for name in d.dataset.unique():
            benchmarks.setdefault(name, {})[key] = {
                m: table.loc[(name, m)].tolist() for m in d.method.unique()
            }
    overall = {
        key: {
            m: np.mean([data[key][m] for data in benchmarks.values()], axis=0).tolist()
            for m in d.method.unique()
        }
        for key in ("rank", "entropy")
    }
    metric_average = np.mean(list(overall["entropy"].values()), axis=0)
    family_means = {
        name: float(np.mean([metric_average[METRICS.index(m)] for m in members]))
        for name, members in FAMILIES.items()
    }
    return {
        "datasets": benchmarks,
        "overall": overall,
        "runs": runs,
        "series": d.groupby("dataset").series.nunique().to_dict(),
        "focus": d.loc[d.focus == 1, "dataset"].iloc[0],
        "units": "nats",
        "metrics": list(METRICS),
        "families": {k: list(v) for k, v in FAMILIES.items()},
        "family_means": family_means,
        "excluded_from_families": ["Precision@k"],
    }


def plot_rank_entropy(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use the source layout; mark observed categories, not intermediate experiments."""
    stats = entropy_summary(frame)
    fig = plt.figure(figsize=(9.5, 6.95), layout="constrained")
    layout = fig.add_gridspec(3, 2, width_ratios=[1.37, 1], height_ratios=[1, 1, 0.65])
    x = np.arange(len(METRICS))
    dense = np.linspace(x.min(), x.max(), 300)
    for col, (label, result) in enumerate(
        [("All datasets", stats["overall"]), (stats["focus"], stats["datasets"][stats["focus"]])]
    ):
        for row, key in enumerate(("rank", "entropy")):
            ax = fig.add_subplot(layout[row, col])
            frame_axes(ax, look)
            for i, (name, values) in enumerate(result[key].items()):
                options = stroke(look, i, name, marker="o" if look.source_colors(kind) else None)
                marker = options.pop("marker")
                spline = make_interp_spline(x, values, k=3)
                line = spline(dense)
                # Do not draw impossible smooth ranks or negative entropies.
                lower, upper = (1, len(result[key])) if key == "rank" else (0, np.inf)
                if (line < lower - 1e-10).any() or (line > upper + 1e-10).any():
                    ax.plot(x, values, **options)
                else:
                    ax.plot(dense, line, **options)
                ax.plot(
                    x,
                    values,
                    marker=marker,
                    markersize=look.spec["marker_size"] * 0.81,
                    ls="none",
                    color=options["color"],
                    label=name if not row and not col else None,
                )
            ax.set_xticks(x, METRICS, rotation=90, fontsize="x-small")
            ax.tick_params(axis="x", labelbottom=bool(row))
            if not row:
                ax.set_title(label, fontsize="small")
            if look.spec["grid"]:
                ax.grid(True, axis="x", ls=":")
            ax.set_ylabel("Rank (mean)" if not row else "Entropy (nats)")
            ax.margins(x=0.018)
    lower = fig.add_subplot(layout[2, :])
    labels = list(stats["family_means"])
    lower.barh(labels, list(stats["family_means"].values()), height=0.7, color=look.color(0))
    lower.invert_yaxis()
    lower.set_xlim(left=0)
    lower.set_xlabel("Mean rank entropy (nats)")
    lower.grid(look.spec["grid"], axis="x")
    legend(fig, look, ncols=min(5, len(stats["overall"]["rank"])), fontsize="small")
    return (
        fig,
        (
            f"每条序列先对 {stats['runs']} 次得分取均值，再按方法降序取平均秩。"
            "按数据集分别求秩的均值和经验 Shannon 熵（自然对数），左侧跨数据集等权，右侧为指定数据集。"
            "折线用于引导阅读，仅标记处有观测；样条越出有效范围时改直线。"
            "下图按作者脚本分组，Precision@k 不进入阈值组，熵轴从零开始。"
            "低熵仅表示同一数据集内部名次稳定，不保证准确或无偏。"
        ),
        stats,
    )
