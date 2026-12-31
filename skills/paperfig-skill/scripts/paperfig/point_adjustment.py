"""Kim et al. (AAAI 2022): point adjustment is an evaluation rule, not a detector."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import kendalltau, pearsonr

from .data import require, unit, validate
from .event_ranges import continuous, intervals
from .layout import legend
from .panels import complete, constant, frame_axes, integers, panels, stroke
from .style import Look

COVERAGE = tuple(range(0, 101, 10))


def adjust(truth: np.ndarray, prediction: np.ndarray, k: int) -> np.ndarray:
    """Fill each true run only if its detected fraction strictly exceeds k percent."""
    require(type(k) is int and 0 <= k <= 100, "Expected integer coverage between 0 and 100")
    require(len(truth) == len(prediction), "Predictions and labels must align")
    segments = intervals(truth)
    intervals(prediction)
    output = np.asarray(prediction, dtype=bool).copy()
    for i, j in segments:
        if 100 * int(output[i:j].sum()) > k * int(j - i):
            output[i:j] = True
    return output


def _track(frame: pd.DataFrame) -> pd.DataFrame:
    """Align two detectors at one externally chosen threshold each, never retune on test."""
    d = validate(frame, "method step# truth# score# threshold#", "method step")
    if "series" in d:
        require(d.series.nunique(dropna=False) == 1, "Compare both detectors on one series")
    require(d.method.nunique() == 2, "Expected two detectors on the same series")
    complete(d, "method step")
    constant(d, "method", "threshold")
    constant(d, "step", "truth")
    if "split" in d:
        require(
            d.split.nunique() == 1 and d.split.iloc[0] in ("validation", "test"),
            "Use one held-out evaluation series, not training scores",
        )
    return d


def pa_summary(frame: pd.DataFrame) -> dict:
    """Count each event once; unseen time points are never true negatives."""
    d = _track(frame)
    stats = {}
    for method, block in d.groupby("method", sort=False):
        data = continuous(block, "truth")
        y = data.truth.to_numpy(bool)
        pred = (data.score > data.threshold).to_numpy(bool)
        positive = int(y.sum())
        fp = int(pred[~y].sum())
        hit = int(pred[y].sum())
        segments = intervals(y)
        lengths = segments[:, 1] - segments[:, 0]
        prefix = np.r_[0, np.cumsum(pred)]
        found = prefix[segments[:, 1]] - prefix[segments[:, 0]]
        counts = []
        for k in COVERAGE:
            passing = 100 * found > k * lengths
            tp = hit + int((lengths - found)[passing].sum())
            counts.append(
                {
                    "k": k,
                    "passing_events": int(passing.sum()),
                    "tp": tp,
                    "fp": fp,
                    "fn": positive - tp,
                    "f1": 2 * tp / (positive + tp + fp),
                }
            )
        f1 = [v["f1"] for v in counts]
        stats[method] = {
            "threshold": float(data.threshold.iloc[0]),
            "hits_before": hit,
            "curve": counts,
            "normalized_auc": float(trapezoid(f1, COVERAGE) / 100),
        }
    return {
        "n": len(y),
        "events": len(segments),
        "positive_points": positive,
        "lengths": lengths.tolist(),
        "methods": stats,
        "comparison": "strictly greater",
    }


def plot_pa_sweep(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Fill the area under each reported fixed-threshold curve."""
    stats = pa_summary(frame)
    fig, ax = plt.subplots(figsize=(4.35, 2.88), layout="constrained")
    frame_axes(ax, look, True)
    for i, (name, row) in enumerate(stats["methods"].items()):
        y = [r["f1"] for r in row["curve"]]
        options = stroke(look, i, name, marker=("X", "o")[i], line=("--", "-")[i])
        label = f"{name} (AUC: {row['normalized_auc']:.2f})"
        ax.plot(COVERAGE, y, label=label, **options)
        ax.fill_between(COVERAGE, 0, y, alpha=look.spec["band_alpha"], color=options["color"])
    ax.set(
        xlim=(-1, 101), ylim=(0, 1.035), xlabel="Coverage threshold K (%)", ylabel="F1 after PA%K"
    )
    legend(fig, look, ncols=1)
    return (
        fig,
        (
            f"同一测试或验证序列的 {stats['events']} 个异常事件，原始预测为分数严格大于各自固定阈值。"
            "事件内已检出点占比严格大于 K% 才补齐；0 为普通点调整，100 为原始 F1，区间外的误报保留。"
            "图例面积按 11 个点梯形积分后除以 100，并非 PR-AUC 或 ROC-AUC。"
            "固定分数阈值是本实现约定；不可解释为可部署的后处理。"
        ),
        stats,
    )


def plot_pa_trace(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Share the middle binary track only when both detectors actually coincide."""
    d = _track(frame)
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(6.65, 3.31),
        layout="constrained",
        gridspec_kw={"height_ratios": [1.1, 0.62, 1.1]},
    )
    tracks = []
    raw = {}
    for i, (name, block) in enumerate(d.groupby("method", sort=False)):
        data = continuous(block, "truth")
        y = data.truth.to_numpy(bool)
        x = data.step.to_numpy(int)
        threshold = float(data.threshold.iloc[0])
        prediction = (data.score > threshold).to_numpy(bool)
        tracks.append(adjust(y, prediction, 0))
        raw[name] = {
            "threshold": threshold,
            "raw_tp": int(prediction[y].sum()),
            "raw_fp": int(prediction[~y].sum()),
        }
        ax = axes[2 * i]
        color = look.spec["series"].get(name, {}).get("color", look.color(0))
        ax.plot(x, data.score, color=color, lw=look.spec["line_width"] * 0.72)
        ax.axhline(threshold, ls="--", color=look.color(2), lw=0.95)
        ax.set_ylabel(name)
    require(
        np.array_equal(*tracks),
        "The two adjusted predictions differ. Use pa_sweep instead of a shared track.",
    )
    segments = intervals(y)
    for ax in axes:
        for i, j in segments:
            ax.axvspan(int(x[i]) - 0.5, int(x[j - 1]) + 0.5, color=look.color(2), alpha=0.21, lw=0)
        ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    axes[1].stairs(
        tracks[0].astype(int), np.r_[x - 0.5, x[-1] + 0.5], baseline=None, color=look.color(1)
    )
    axes[1].set(ylim=(-0.14, 1.14), yticks=[0, 1], ylabel="After PA")
    axes[-1].set_xlabel("Time step")
    stats = {
        "n": len(x),
        "truth_events": (segments + int(x[0])).tolist(),
        "adjusted_events": (intervals(tracks[0]) + int(x[0])).tolist(),
        "coordinates": "half-open",
        "methods": raw,
    }
    return (
        fig,
        (
            "上下为两组逐点分数，虚线为各自固定阈值，阴影为真实异常事件。"
            "中间是经核对完全相同的点调整后预测。命中任一点即补齐该真实事件，"
            "保留区间外误报；外观一致不表示两者具有相同的定位能力。"
        ),
        stats,
    )


def correlation_summary(frame: pd.DataFrame) -> dict:
    """Estimate paired method-level correlation, without assuming the published subset."""
    d = validate(frame, "dataset method f1# f1_pa#", "dataset method")
    unit(d.f1)
    unit(d.f1_pa)
    complete(d, "dataset method")
    require(
        d.dataset.nunique() == 2 and d.method.nunique() >= 3,
        "Use paired scores for at least three methods on both datasets",
    )
    result = {}
    for name, b in d.groupby("dataset", sort=False):
        require(
            min(b.f1.nunique(), b.f1_pa.nunique()) >= 2,
            "Correlation undefined for a constant score",
        )
        result[name] = {
            "methods": b.method.tolist(),
            "f1": b.f1.tolist(),
            "f1_pa": b.f1_pa.tolist(),
            "kendall_b": float(kendalltau(b.f1, b.f1_pa, variant="b").statistic),
            "pearson": float(pearsonr(b.f1, b.f1_pa).statistic),
        }
    return result


def plot_pa_correlation(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show method-level agreement in both rank and value, without an assumed fit."""
    stats = correlation_summary(frame)
    fig, axes = panels(2, 2, (3.02, 2.96), look, True)
    for i, (ax, (name, values)) in enumerate(zip(axes, stats.items())):
        ax.scatter(
            values["f1"],
            values["f1_pa"],
            marker=("*", "o")[i],
            color=look.color(i),
            s=(95, 48)[i],
            linewidths=0.5,
            edgecolors="white",
            zorder=3,
        )
        ax.set_title(name)
        ax.set_xlabel(f"F1\nKRC: {values['kendall_b']:.2f}    PCC: {values['pearson']:.2f}")
        ax.set_ylabel("F1 after PA")
        ax.margins(0.10)
    return (
        fig,
        (
            "各点为同一方法在同一数据集的逐点 F1 与点调整后 F1。"
            "KRC 为 Kendall 秩相关（tau-b），PCC 为 Pearson 相关，按方法配对。"
            "记录实际纳入方法，不能从已发表的最优分数推断两列采用相同阈值。"
        ),
        stats,
    )


def plot_window_fone(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Present Case 2 window length sensitivity, not point adjustment thresholds."""
    d = validate(frame, "dataset window# f1#", "dataset window")
    integers(d.window, 1)
    unit(d.f1)
    complete(d, "dataset window")
    require(
        2 <= d.dataset.nunique() <= 5 and d.window.nunique() >= 3,
        "Use 2-5 datasets at the same three or more window lengths",
    )
    fig, ax = plt.subplots(figsize=(4.7, 2.97), layout="constrained")
    frame_axes(ax, look, True)
    stats = {}
    for i, (name, b) in enumerate(d.groupby("dataset", sort=False)):
        b = b.sort_values("window")
        options = stroke(
            look, i, name, marker=("s", "X", "D", "P", "o")[i], line=(":", "--", "-.", "-.", "-")[i]
        )
        ax.plot(b.window, b.f1, label=name, **options)
        stats[name] = {"window": b.window.astype(int).tolist(), "f1": b.f1.tolist()}
    ax.set(xlabel="Window size (steps)", ylabel="F1")
    legend(fig, look, ncols=3)
    return (
        fig,
        (
            "输入窗口本身的二范数作为异常分数，横轴为步长 1 下的窗口长度。"
            "每点是对应数据集与窗口的逐点 F1，不做点调整或插值。"
            "数据归一化、窗口标签对齐与分数阈值选择要在外部说明。"
        ),
        stats,
    )


def uniform_summary(frame: pd.DataFrame) -> dict:
    """Separate the observed Fig. 2 convention from Appendix A1.1 for one segment."""
    d = validate(frame, "design prevalence# length# threshold#", "length threshold")
    integers(d.length, 1)
    complete(d, "length threshold")
    require(
        d.design.nunique() == 1 and d.design.iloc[0] in {"figure", "appendix"},
        "Specify one design: figure or appendix",
    )
    require(
        d.prevalence.nunique() == 1 and 0 < d.prevalence.iloc[0] < 1,
        "Use one anomaly fraction strictly between 0 and 1",
    )
    require(
        2 <= d.length.nunique() <= 8 and d.threshold.nunique() >= 3,
        "Use 2-8 segment lengths and at least three thresholds",
    )
    unit(d.threshold)
    prevalence = float(d.prevalence.iloc[0])
    design = d.design.iloc[0]
    if design == "figure":
        require(
            prevalence == 0.05 and set(d.length) == {100, 500, 1000, 2000, 5000},
            "The empirically checked figure convention is limited to Fig. 2",
        )
        require(
            d.threshold.min() >= 0.88 and d.threshold.max() == 1,
            "Use the original displayed range within 0.88-1, including 1",
        )
    levels = np.sort(d.threshold.unique()).astype(float)
    results = {}
    for length in sorted(d.length.unique()):
        # Eq. (9) with a single run: the chance that at least one score exceeds t.
        recall = 1.0 - np.power(levels, int(length))
        tp = prevalence * recall
        fp = 1 - levels
        figure = 2 * tp / (prevalence + tp + fp)
        appendix = 2 * tp / (prevalence + tp + fp * (1 - prevalence))
        results[str(int(length))] = {
            "recall": recall.tolist(),
            "figure": figure.tolist(),
            "appendix": appendix.tolist(),
            "negative_recall_in_printed_eq6": int(np.sum(levels ** int(length) > prevalence)),
        }
    return {
        "design": design,
        "prevalence": prevalence,
        "threshold": levels.tolist(),
        "curves": results,
    }


def plot_uniform_pa(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Reconstruct the plotted path or the corrected population-rate calculation."""
    stats = uniform_summary(frame)
    fig, ax = plt.subplots(figsize=(4.7, 3.25), layout="constrained")
    frame_axes(ax, look, True)
    for i, (length, values) in enumerate(stats["curves"].items()):
        ax.plot(
            stats["threshold"],
            values[stats["design"]],
            label=length,
            **stroke(look, i, length, marker=""),
        )
    ax.set(xlabel="Threshold", ylabel="F1 after PA", ylim=(-0.025, 1.025))
    ax.margins(x=0.018)
    ax.legend(title="Length", loc="best", fontsize="small", frameon=True, framealpha=0.82)
    design = (
        "按图 2 的曲线重建，误报项未乘正常比例，不能作为总体 F1 的理论公式。"
        if stats["design"] == "figure"
        else "按作者扩展版附录 A1.1 的式（9）和（10）以单段计算，误报项乘正常比例。"
    )
    return (
        fig,
        (
            f"独立均匀随机得分，单个异常段，异常点比例 {stats['prevalence']:.1%}。"
            + design
            + "阈值为 1 时无检出，F1 取零。正文式（6）按字面可能产生负召回率，不作有效概率。"
            "审计并列两条路径。总体混淆率的比值并非有限样本 F1 的期望。"
        ),
        stats,
    )
