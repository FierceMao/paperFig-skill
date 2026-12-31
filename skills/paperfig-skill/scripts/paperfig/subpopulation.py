"""Four diagnostics and two comparisons from the SubpopBench study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.stats import entropy

from .data import require, validate
from .panels import complete, constant, integers, ordered
from .style import Look, cell_text

SHIFTS = {
    "SC": "Spurious Correlations",
    "AI": "Attribute Imbalance",
    "CI": "Class Imbalance",
    "AG": "Attribute Generalization",
}
CHOICES = ("uniform", "sampling", "weight")
S_LABELS = ("uniform", "bal. sampling", "bal. weight")
MEASURES = {
    "wga": "最差联合组准确率",
    "accuracy": "总体准确率",
    "min_attr_auroc": "最差属性组 AUROC",
}


def _entropy(counts: np.ndarray) -> tuple[float, float | None]:
    """Normalize on the empirical training support only; a singleton is undefined."""
    values = counts[counts > 0]
    raw = float(entropy(values, base=2))
    return raw, float(raw / np.log2(len(values))) if len(values) > 1 else None


def shift_statistics(frame: pd.DataFrame) -> dict:
    """Separate attribute association, two marginal skews and missing joint support."""
    d = validate(frame, "dataset attribute label train_n# test_n#", "dataset attribute label")
    integers(d.train_n)
    integers(d.test_n)
    if "unseen" not in d:
        d["unseen"] = ""
    # A numeric indicator with blank cells is often inferred as float by pandas.
    flags = d.unseen.astype("string").fillna("").str.strip()
    d["unseen"] = flags.replace({"0.0": "0", "1.0": "1"})
    require(
        d.unseen.isin(["", "0", "1"]).all(),
        "unseen must be 0 or 1 for unavailable attribute identities, otherwise blank",
    )
    result = {}
    for dataset, block in d.groupby("dataset", sort=False):
        require(block.train_n.sum() > 0 and block.test_n.sum() > 0, "Need training and test data")
        complete(block, "attribute label")
        table = block.pivot(index="attribute", columns="label", values="train_n").to_numpy(float)
        label_h, ci = _entropy(table.sum(axis=0))
        require(ci is not None, "Need at least two represented training labels")
        unseen = block.unseen
        if "NA" in set(block.attribute):
            require(block.attribute.nunique() == 1, "Do not mix missing and observed attributes")
            require(
                unseen.nunique() == 1 and unseen.iloc[0] in ("0", "1"),
                "Without attributes document the held-out domain status",
            )
            sc = ai = None
            ag = int(unseen.iloc[0])
            count = None
        else:
            require(unseen.eq("").all(), "Do not override measurable unseen combinations")
            attr_h, ai = _entropy(table.sum(axis=1))
            joint_h, _ = _entropy(table.ravel())
            mi = max(0.0, label_h + attr_h - joint_h)
            sc = min(1.0, 2 * mi / (label_h + attr_h))
            count = int(((block.train_n == 0) & (block.test_n > 0)).sum())
            ag = int(count > 0)
        result[dataset] = {"SC": sc, "AI": ai, "CI": ci, "AG": ag, "unseen_cells": count}
    return result


def plot_shift_profile(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Follow Figure 2, including the two reversed normalized entropy scales."""
    stats = shift_statistics(frame)
    require(1 <= len(stats) <= 30, "Use up to 30 datasets per chart")
    fig, axes = plt.subplots(
        1, 4, sharey=True, figsize=(8.0, max(2.4, 1.2 + len(stats) * 0.25)), layout="constrained"
    )
    positions = np.arange(len(stats))
    for i, (ax, name) in enumerate(zip(axes, SHIFTS)):
        vals = [v[name] if v[name] is not None else np.nan for v in stats.values()]
        ax.hlines(positions, 0, 1, color=look.spec["muted"], lw=0.55, alpha=0.55)
        ax.plot(
            vals,
            positions,
            marker=("o", "s", "^", "D")[i] if look.spec["palette"] == "mono" else "o",
            ms=look.spec["marker_size"] * 1.15,
            ls="none",
            color=look.color(i),
        )
        ax.set_yticks(positions, list(stats))
        ax.set_ylim(len(stats) - 0.5, -0.5)
        ax.set_xlim((1.045, -0.045) if name in ("AI", "CI") else (-0.045, 1.045))
        ax.set_xticks([0, 0.5, 1] if i == 3 else [0, 0.25, 0.5, 0.75, 1])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=7.4)
        ax.set_title(name, color=look.spec["muted"], weight="bold", fontsize=9)
        ax.set_xlabel(("norm. I(A; Y)", "norm. H(A)", "norm. H(Y)", "Unseen group")[i], fontsize=8)
        ax.annotate(
            ("more associated", "more imbalance", "more imbalance", "unseen at test")[i] + "  →",
            xy=(0.96, 0),
            xycoords="axes fraction",
            xytext=(0, -31),
            textcoords="offset points",
            color=look.spec["muted"],
            fontsize=6.6,
            ha="right",
            va="top",
            annotation_clip=False,
        )
    return (
        fig,
        (
            "从左到右为属性与标签的归一化互信息、属性和类别的归一化熵、测试中存在训练未见组的指示量。"
            "前 3 列仅用训练计数；中间两轴反向，越向右越不均衡。空位表示属性不可得或熵分母为零。"
            "最后一列仅用于检查测试支持集。高相关不等于模型确实利用了该属性。"
        ),
        stats,
    )


def _shift_scores(frame: pd.DataFrame, fields: str, keys: str, value: str) -> pd.DataFrame:
    """Require one declared dominant shift per dataset and percentage inputs."""
    d = validate(frame, f"dataset shift {value}# " + fields, "dataset " + keys)
    constant(d, "dataset", "shift")
    require(set(d["shift"]) == set(SHIFTS), "Expected all four shift types: SC, AI, CI, AG")
    require(d[value].between(0, 100).all(), "Use a percentage in [0, 100]")
    return d


def improvement_summary(frame: pd.DataFrame) -> dict:
    """Preserve the input uncertainty convention without inferring paired errors."""
    d = _shift_scores(frame, "method measure error_type error_pp#", "method", "score_pct")
    constant(d, "dataset", "measure")
    require(set(d.measure) <= set(MEASURES), "Declare wga, accuracy or min_attr_auroc")
    require(d.error_pp.between(0, 100).all(), "Use non-negative uncertainty in percentage points")
    require(
        d.error_type.nunique() == 1 and d.error_type.iloc[0] in ("sd", "se", "reported"),
        "Declare sd, se or reported once per input; do not mix them",
    )
    complete(d, "method dataset")
    methods = [s for s in ordered(d, "method") if s != "ERM"]
    require("ERM" in set(d.method) and 1 <= len(methods) <= 8, "Use ERM and up to eight treatments")
    result = {
        "methods": methods,
        "datasets": {},
        "outside_source_axis": [],
        "error_type": d.error_type.iloc[0],
    }
    for code in SHIFTS:
        for name, block in d[d["shift"] == code].groupby("dataset", sort=False):
            by_method = block.set_index("method")
            erm = float(by_method.at["ERM", "score_pct"])
            mean = by_method.loc[methods, "score_pct"].to_numpy()
            gains = mean - erm
            spread = by_method.loc[methods, "error_pp"].to_numpy()
            result["datasets"][name] = {
                "shift": code,
                "measure": by_method.at["ERM", "measure"],
                "erm": erm,
                "erm_error": float(by_method.at["ERM", "error_pp"]),
                "method_means": mean.tolist(),
                "gain_pp": gains.tolist(),
                "method_error": spread.tolist(),
            }
            result["outside_source_axis"].extend(
                [name, method] for method, value in zip(methods, gains) if value < -10 or value > 20
            )
    return result


def plot_worst_gain(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Retain negative effects and every error whisker even outside Figure 1's limits."""
    stats = improvement_summary(frame)
    datasets = stats["datasets"]
    methods = stats["methods"]
    require(len(datasets) <= 20, "Use at most twenty datasets per chart")
    fig, ax = plt.subplots(figsize=(max(9.6, 1.02 * len(datasets)), 3.62), layout="constrained")
    x = np.arange(len(datasets))
    width = 0.72 / len(methods)
    shifts = np.array([block["shift"] for block in datasets.values()])
    for i, m in enumerate(methods):
        vals = [block["gain_pp"][i] for block in datasets.values()]
        spread = [block["method_error"][i] for block in datasets.values()]
        color = look.spec["series"].get(m, {}).get("color", look.color(i))
        mono = look.spec["palette"] == "mono"
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            vals,
            yerr=spread,
            width=width,
            error_kw={"elinewidth": 0.63, "ecolor": look.spec["ink"], "capsize": 0},
            color=color,
            label=m,
            alpha=0.86,
            hatch=("/", "\\", "x", "-", "+", "o", ".", "*")[i] if mono else None,
            edgecolor=look.spec["ink"] if mono else "none",
            lw=0.25,
        )
    for code, title in SHIFTS.items():
        idx = np.flatnonzero(shifts == code)
        if idx[0]:
            ax.axvline(idx[0] - 0.5, color=look.spec["muted"], lw=0.55, alpha=0.6)
        label = title if len(idx) >= 2 or len(datasets) <= 6 else code
        ax.text(
            idx.mean(),
            1.025,
            label,
            ha="center",
            va="bottom",
            transform=ax.get_xaxis_transform(),
            fontsize=8,
            color=look.spec["muted"],
        )
    ax.axhline(0, ls=(0, (2, 2)), color=look.spec["ink"], lw=0.71)
    ax.set_xticks(
        x, list(datasets), fontsize=7.9, rotation=25 if max(map(len, datasets)) > 12 else 0
    )
    ax.set_xlim(-0.5, len(x) - 0.5)
    measures = {v["measure"] for v in datasets.values()}
    metric_label = {
        "wga": "Worst-group accuracy",
        "accuracy": "Accuracy",
        "min_attr_auroc": "Worst-attribute AUROC",
    }
    ylabel = metric_label[next(iter(measures))] if len(measures) == 1 else "Score"
    ax.set_ylabel(ylabel + " gain over ERM (pp)")
    description = (
        MEASURES[next(iter(measures))] + "。"
        if len(measures) == 1
        else "；".join(
            label + "：" + "、".join(k for k, v in datasets.items() if v["measure"] == key)
            for key, label in MEASURES.items()
            if key in measures
        )
        + "。"
    )
    low, high = ax.get_ylim()
    ax.set_ylim(min(-10, low), max(20, high))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        ncols=min(4, len(methods)),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.115),
        fontsize=7.5,
        frameon=False,
        handlelength=1.6,
    )
    error_name = {"sd": "标准差", "se": "标准误", "reported": "原表 ± 值（类型未确认）"}[
        stats["error_type"]
    ]
    return (
        fig,
        (
            "按主导偏移类型分组。柱高为各方法平均测试得分减去同数据集、同指标的 ERM 均值，单位为百分点。"
            f"所用指标为{description}"
            f"细线将各方法的{error_name}平移至差值位置，不是配对差值区间；ERM 的波动另存审计。"
            "保留负差及超出原图范围的误差线。各数据集的属性可见性和验证选模条件见实验说明。"
        ),
        stats,
    )


def stage_summary(frame: pd.DataFrame) -> dict:
    """Separate per-dataset inputs from explicitly published shift means."""
    axes = "representation classifier_rule"
    scope = "dataset"
    if "scope" in frame:
        require(frame.scope.nunique(dropna=False) == 1, "Do not mix aggregation levels")
        scope = str(frame.scope.iloc[0])
        require(scope in {"dataset", "published_mean"}, "Unknown aggregation level")
    if scope == "published_mean":
        require("dataset" not in frame, "Published means must not carry a dataset identifier")
        d = validate(frame, "shift wga_pct# " + axes, "shift " + axes)
        require(set(d["shift"]) == set(SHIFTS), "Expected SC, AI, CI and AG")
        require(d.wga_pct.between(0, 100).all(), "Use percentages in [0, 100]")
    else:
        d = _shift_scores(frame, axes, axes, "wga_pct")
    require(
        set(d.representation) == set(CHOICES) and set(d.classifier_rule) == set(CHOICES),
        "Use uniform, sampling and weight in both stages",
    )
    complete(d, ("shift " if scope == "published_mean" else "dataset ") + axes)
    result = {}
    for code in SHIFTS:
        block = d[d["shift"] == code]
        if scope == "published_mean":
            matrix = block.pivot(
                index="representation", columns="classifier_rule", values="wga_pct"
            )
        else:
            matrix = block.groupby(axes.split()).wga_pct.mean().unstack()
        result[code] = {
            "scope": scope,
            "datasets": ordered(block, "dataset") if scope == "dataset" else None,
            "mean_wga_pct": matrix.loc[list(CHOICES), list(CHOICES)].to_numpy().tolist(),
        }
    return result


def plot_stage_balance(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Make the four 3-by-3 grids in Figure 3 with individual color ranges."""
    stats = stage_summary(frame)
    fig, axes = plt.subplots(1, 4, figsize=(13.35, 3.27), layout="constrained")
    for i, (ax, (code, subtitle)) in enumerate(zip(axes, SHIFTS.items())):
        data = np.array(stats[code]["mean_wga_pct"])
        if look.source_colors(kind):
            cmap = plt.get_cmap(("PuBu", "Greens", "Purples", "OrRd")[i])
        else:
            cmap = LinearSegmentedColormap.from_list(code, ["#FAFAFA", look.color(i)])
        norm = Normalize(data.min(), data.max()) if np.ptp(data) > 0 else Normalize(0, 100)
        im = ax.imshow(data, cmap=cmap, norm=norm, interpolation="nearest")
        for (row, col), value in np.ndenumerate(data):
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color=cell_text(cmap(norm(value))),
            )
        ax.set_xticks(range(3), S_LABELS, fontsize=7)
        ax.set_yticks(range(3), S_LABELS, rotation=90, va="center", fontsize=7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set(xlabel="Classifier Learning", ylabel="Representation Learning")
        ax.set_title(subtitle, fontsize=9)
        cb = fig.colorbar(
            im, ax=ax, shrink=0.64, fraction=0.045, pad=0.064, anchor=(0, 0.2), panchor=False
        )
        cb.ax.tick_params(labelsize=6, length=1.6)
        cb.ax.set_title("WGA (%)", fontsize=6.4, pad=4)
    provenance = (
        "这里只转绘已发表的组均值，不能恢复各数据集结果。"
        if stats["SC"]["scope"] == "published_mean"
        else ""
    )
    return (
        fig,
        (
            "依次为虚假相关、属性不平衡、类别不平衡和属性泛化。行表示表征学习，列表示分类头学习，"
            "策略依次为常规训练、平衡采样与逆频率加权。每格为同一偏移类型下逐数据集最差组准确率的等权均值（%）。"
            f"{provenance}各面板独立色标，不能跨面板用深浅比较，也不能从均值推断单个子群的改善。"
        ),
        stats,
    )
