"""Source-specific loss, calibration, ROC/PR and SMOTE diversity recipes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

RULES = ("5", "sqrt(n)", "0.01n", "0.1n", "0.3n", "0.8n")


def nearest_mean(original: np.ndarray, query: np.ndarray) -> float:
    """Mean Euclidean distance to the nearest original point, with no self deletion."""
    require(
        original.ndim == query.ndim == 2 and original.shape[1] == query.shape[1],
        "Inconsistent feature dimensions",
    )
    require(len(original) > 0 and len(query) > 0, "Empty point set")
    return float(cKDTree(original).query(query, k=1)[0].mean())


def plot_diversity(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Separate the paper's ratio of means and the two appendix estimands."""
    real = kind == "phoneme_diversity"
    absolute = kind == "absolute_distance"
    allowed = ("", "paper") if real else ("",) if absolute else ("", "author-bars")
    require(ref in allowed, f"Unknown distance convention for {kind}")
    with_reference = not absolute or "fresh_dist" in frame
    fields = "n# rule repeat m# synthetic_dist#"
    d = validate(frame, fields + (" fresh_dist#" if with_reference else ""))
    complete(d, "n rule repeat")
    integers(d.n, 6)
    integers(d.m, 1)
    require(d.repeat.nunique() >= 2 and d.n.nunique() >= 2, "Use at least two n and two repeats")
    require(
        (d.m == d.n).all() if real else d.m.nunique() == 1,
        "Phoneme requires m=n after splitting; uniform studies require a common m",
    )
    require(set(d.rule) == set(RULES), "Expected the six neighbor rules: " + ", ".join(RULES))
    require((d.synthetic_dist >= 0).all(), "Distances must be nonnegative")
    if with_reference:
        require((d.fresh_dist > 0).all(), "Reference must be positive")
        constant(d, "n repeat", "fresh_dist")
    fig, axes = panels(1, 1, (5.1, 3.98), look)
    ax = axes[0]
    rep = int(d.repeat.nunique())
    m = "n" if real else int(d.m.iloc[0])
    info = {
        "repeats": rep,
        "m": m,
        "n": sorted(d.n.unique().tolist()),
        "ratios": {},
        "mean_of_ratios": {},
        "absolute": {},
        "whiskers": {},
    }
    if absolute:
        estimand = "absolute"
        note = f"每组生成 {m} 个样本，报告到最近原点的欧氏距离均值及 {rep} 次重复间总体标准差，不作归一化。"
    elif real and not ref:
        estimand = "mean_of_ratios"
        note = (
            f"每次从少数类无放回抽取 2n 行并等分，每组生成 n 个点。按作者代码，"
            f"报告 {rep} 次距离比的均值及总体标准差；不是两个均值之比。"
        )
    else:
        estimand = "ratios"
        note = (
            (
                "每次从少数类无放回抽取 2n 行并等分，用前半集生成 n 个点，后半集作参照，"
                if real
                else f"每次使用 {m} 个合成点和等量独立参照点，"
            )
            + "计算到最近原点的平均欧氏距离；"
            + f"先对 {rep} 次重复分别取平均，再相除。"
        )
        if ref == "author-bars":
            note += "仅供核图：按作者脚本，线段是未归一化分子距离的总体标准差，与纵轴单位不同，不表示比值不确定性。"
    info["estimand"] = estimand
    info["whisker_measure"] = (
        "ratio_sd"
        if real and not ref
        else "absolute_sd"
        if absolute or ref == "author-bars"
        else "none"
    )
    labels = ("5", r"$\sqrt{n}$", *[f"{p} × n" for p in ("0.01", "0.1", "0.3", "0.8")])
    if with_reference:
        d["per_trial"] = d.synthetic_dist / d.fresh_dist
    for i, rule in enumerate(RULES):
        grouped = d[d.rule == rule].groupby("n", sort=True)
        means = grouped.mean(numeric_only=True)
        if with_reference:
            info["ratios"][rule] = (means.synthetic_dist / means.fresh_dist).tolist()
            info["mean_of_ratios"][rule] = means.per_trial.tolist()
        info["absolute"][rule] = means.synthetic_dist.tolist()
        bars = None
        if info["whisker_measure"] != "none":
            column = "per_trial" if info["whisker_measure"] == "ratio_sd" else "synthetic_dist"
            bars = grouped[column].std(ddof=0).tolist()
            info["whiskers"][rule] = bars
        ax.errorbar(
            means.index,
            info[estimand][rule],
            yerr=bars,
            ecolor=look.spec["ink"] if real and i < 2 else "#C7C7C7",
            elinewidth=0.86,
            capsize=2.4,
            capthick=0.7,
            **stroke(look, i, rule, marker="o" if look.spec["palette"] != "mono" else None),
            label=f"K = {labels[i]}",
            ms=look.spec["marker_size"] * 0.65,
            lw=look.spec["line_width"] * 0.77,
        )
    ylabel = (
        r"$\bar{C}(Z,X)$"
        if absolute
        else r"$\bar{C}(Z,X)/\bar{C}(\tilde{X},X)$"
        if real and ref
        else r"$\overline{C(Z,X)/C(\tilde{X},X)}$"
        if real
        else "d(Z, X)"
    )
    ax.set(xlabel="Number of initial minority samples (n)", ylabel=ylabel)
    ax.yaxis.label.set_parse_math(True)
    legend(
        ax,
        loc="upper left"
        if real
        else "upper right"
        if absolute
        else "center right"
        if d.n.max() >= 50000
        else "best",
        fontsize="x-small",
    )
    ax.get_legend().get_texts()[1].set_parse_math(True)
    return fig, note, info


def loss_curve(pt: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate the sorted normalized focal loss, not the empirical count CDF."""
    require(len(pt) > 0 and (pt > 0).all() and (pt <= 1).all(), "Need 0 < p_t <= 1 in both groups")
    losses = -((1 - pt) ** gamma) * np.log(pt)
    require(losses.sum() > 0, "A zero-total loss cannot be normalized")
    return np.linspace(0, 1, len(pt) + 1), np.r_[0.0, np.cumsum(np.sort(losses)) / losses.sum()]


def plot_loss(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use the same model outputs for all gamma values, split by true label."""
    d = validate(frame, "id truth# score#", "id")
    unit(d.score)
    require(set(d.truth) == {0, 1}, "Use binary foreground (1) and background (0)")
    fig, axes = panels(2, 2, (4.52, 2.53), look, True)
    report = {}
    for ax, (cls, label) in zip(axes, [(1, "foreground"), (0, "background")]):
        scores = d.loc[d.truth == cls, "score"].to_numpy(float)
        pt = scores if cls else 1 - scores
        report[label] = {"n": len(pt), "loss_share_hardest_10pct": {}}
        for j, gamma in enumerate((0, 0.5, 1, 2)):
            x, y = loss_curve(pt, gamma)
            name = f"γ = {gamma}"
            ax.plot(x, y, **stroke(look, j, name, marker=""), label=name)
            report[label]["loss_share_hardest_10pct"][str(gamma)] = float(1 - np.interp(0.9, x, y))
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel=f"fraction of {label} examples",
            ylabel="cumulative normalized loss",
        )
        legend(ax, loc="upper left")
    return (
        fig,
        (
            "固定同一模型的预测，分别在前景和背景内按损失升序排列，纵轴为累积损失占组内总损失的比例。"
            "曲线反映损失集中程度，不表示不同 γ 下重新训练后的性能。"
        ),
        report,
    )


def confidence_bins(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> dict:
    """Right-closed equal bins; empty bins have no empirical accuracy."""
    require(len(correct) == len(confidence) > 0 and bins > 0, "Missing predictions")
    require(((confidence > 0) & (confidence <= 1)).all(), "Expected 0 < confidence <= 1")
    edges = np.arange(1, bins + 1) / bins
    ids = np.searchsorted(edges, confidence, side="left")
    n = np.bincount(ids, minlength=bins)
    avg = np.bincount(ids, weights=confidence, minlength=bins) / np.maximum(1, n)
    acc = np.bincount(ids, weights=correct, minlength=bins) / np.maximum(1, n)
    return {
        "count": n.tolist(),
        "mean_confidence": [float(v) if c else None for c, v in zip(n, avg)],
        "accuracy": [float(v) if c else None for c, v in zip(n, acc)],
        "ece": float(n @ np.abs(acc - avg) / len(ids)),
    }


def plot_reliability(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Recreate the 10-bin display and separately record the paper's 15-bin ECE."""
    d = validate(frame, "id method truth prediction confidence#")
    complete(d, "id method")
    constant(d, "id", "truth")
    methods = ordered(d, "method")
    require(1 <= len(methods) <= 5, "Use 1–5 models per reliability figure")
    fig, axes = panels(2 * len(methods), len(methods), (2.72, 2.62), look, True)
    stats = {}
    for j, method in enumerate(methods):
        block = d[d.method == method]
        conf = block.confidence.to_numpy(float)
        correct = block.prediction.eq(block.truth).to_numpy(float)
        display = confidence_bins(conf, correct)
        stats[method] = {
            "display": display,
            "ece15": confidence_bins(conf, correct, 15)["ece"],
            "accuracy": float(correct.mean()),
            "confidence": float(conf.mean()),
        }
        a, b = axes[j], axes[j + len(methods)]
        for ax in (a, b):
            ax.set(
                xlim=(0, 1), ylim=(0, 1), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6)
            )
            ax.set_box_aspect(1)
            ax.set_facecolor("#f8f8f8")
            ax.tick_params(length=0)
            if j:
                ax.tick_params(labelleft=False)
        if j == 0:
            a.set_ylabel("Fraction of Samples")
            b.set_ylabel("Accuracy")
        a.set_title(method, pad=3)
        centers = np.arange(10) / 10 + 0.05
        a.bar(
            centers,
            np.asarray(display["count"]) / len(block),
            width=0.1,
            color=look.color(0),
            edgecolor="black",
            lw=0.72,
        )
        close = abs(conf.mean() - correct.mean()) < 0.14
        marks = sorted(
            [
                (float(conf.mean()), "Avg. confidence", "--"),
                (float(correct.mean()), "Accuracy", "-."),
            ]
        )
        for index, (v, title, ls) in enumerate(marks):
            a.axvline(v, color="#686868", lw=1.3, ls=ls)
            offset = (-0.044 if not index else 0.044) if close else (-0.035 if v > 0.85 else 0.035)
            a.text(
                np.clip(v + offset, 0.037, 0.963),
                0.96,
                title,
                rotation=90,
                va="top",
                ha="center",
                fontsize="small",
                bbox=dict(fc="white", alpha=0.63, edgecolor="none", pad=0.7),
            )
        mask = np.array(display["count"]) > 0
        values = np.array(display["accuracy"], float)[mask]
        upper = (np.arange(1, 11) / 10)[mask]
        b.bar(centers[mask], values, width=0.1, color=look.color(0), edgecolor="black", lw=0.75)
        b.bar(
            centers[mask],
            upper - values,
            bottom=values,
            width=0.1,
            fc=look.color(1),
            alpha=0.45,
            ec=look.color(1),
            hatch="//",
            lw=0.8,
        )
        b.plot([0, 1], [0, 1], color="#717171", ls="--", lw=1.65)
        b.set_xlabel("Confidence")
        b.text(
            0.96,
            0.065,
            f"Error={100 * (1 - correct.mean()):.1f}",
            ha="right",
            fontsize="large",
            bbox=dict(fc="white", alpha=0.8, ec="#666666", pad=1),
        )
        legend(
            b,
            loc="upper left",
            handles=[
                Patch(fc=look.color(0), ec="black", label="Outputs"),
                Patch(fc=look.color(1), alpha=0.5, hatch="//", label="Gap"),
            ],
        )
    return (
        fig,
        (
            "上排为预测类别置信度的样本占比及全局均值与准确率。下排为 10 个等宽右闭箱的准确率，"
            "斜纹以箱上界作图形参照；Error 为总错误百分比。记录中的 ECE 另按 15 箱的实际平均置信度计算。"
        ),
        stats,
    )


def count_curve(truth: np.ndarray, score: np.ndarray) -> tuple:
    """Follow one threshold path; interpolate in TP/FP space, never linearly in PR."""
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]
    tps = np.r_[0, np.cumsum(truth[order])[ends]]
    fps = np.r_[0, ends + 1] - tps
    tp, fp = [], []
    for i in range(1, len(tps)):
        steps = max(int(tps[i] - tps[i - 1]), 1)
        tp.extend(np.linspace(tps[i - 1], tps[i], steps + 1)[1:])
        fp.extend(np.linspace(fps[i - 1], fps[i], steps + 1)[1:])
    tp, fp = np.asarray(tp), np.asarray(fp)
    p = tp / (tp + fp)
    return fps / fps[-1], tps / tps[-1], np.r_[0.0, tp / tps[-1]], np.r_[p[0], p]


def plot_paired_curves(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use one set of ranked scores for the paired ROC and PR panels."""
    d = validate(frame, "id truth# score#", "id")
    require(set(d.truth) == {0, 1}, "Need positive and negative test observations")
    y, s = d.truth.to_numpy(int), d.score.to_numpy(float)
    fpr, tpr, recall, precision = count_curve(y, s)
    fig, (a, b) = panels(2, 2, (3.04, 3.27), look)
    for ax, x, v, xl, yl, label in [
        (a, fpr, tpr, "False Positive Rate", "True Positive Rate", "(a) ROC curve"),
        (b, recall, precision, "Recall", "Precision", "(b) PR curve"),
    ]:
        ax.plot(x, v, color=look.color(0), lw=look.spec["line_width"] * 0.76)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xl + "\n\n" + label, ylabel=yl)
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_box_aspect(1)
    return (
        fig,
        "同一批样本按相同分数阈值生成 ROC 与 PR 图；同分整体移动，在 TP/FP 计数空间插值后换算精确率。",
        {
            "thresholds": len(fpr) - 1,
            "positives": int(y.sum()),
            "negatives": int((1 - y).sum()),
            "auc_roc": float(roc_auc_score(y, s)),
            "prevalence": float(y.mean()),
        },
    )
