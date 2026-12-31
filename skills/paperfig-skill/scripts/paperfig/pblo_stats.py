"""Paired G-mean ranks and target-ratio sensitivity from the PBLO manuscript."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.stats import chi2, f, norm, studentized_range

from .comparison import holm_adjust
from .data import paired_scores, require, unit, validate
from .panels import complete, frame_axes, stroke
from .style import Look


def inference(frame: pd.DataFrame, ref: str) -> dict:
    """Use midranks but not a tie correction in the manuscript's omnibus test."""
    scores = paired_scores(frame)
    n, k = scores.shape
    require(k >= 3 and ref in scores, "Need >=3 methods and a valid --reference")
    ranks = scores.rank(axis=1, ascending=False, method="average").mean().sort_values(kind="stable")
    q = max(0.0, 12 * n / (k * (k + 1)) * (np.square(ranks).sum() - k * (k + 1) ** 2 / 4))
    denominator = n * (k - 1) - q
    statistic = (n - 1) * q / denominator if denominator > 1e-12 else None
    se = math.sqrt(k * (k + 1) / (6 * n))
    cd = float(studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2) * se)
    diff = ranks.drop(ref) - ranks[ref]
    raw = 2 * norm.sf(np.abs(diff.to_numpy()) / se)
    posthoc = {
        m: {
            "difference": float(v),
            "z": float(v / se),
            "p": float(p),
            "holm": float(h),
            "reject": bool(h < 0.05),
        }
        for (m, v), p, h in zip(diff.items(), raw, holm_adjust(raw))
    }
    # For sorted ranks the maximal contiguous groups have increasing right ends.
    values = ranks.to_numpy()
    spans = []
    last = -1
    for i, low in enumerate(values):
        j = int(np.searchsorted(values, low + cd + 1e-12, side="right")) - 1
        if j > i and j > last:
            spans.append([i, j])
            last = j
    return {
        "datasets": n,
        "methods": k,
        "alpha": 0.05,
        "ranks": ranks.to_dict(),
        "datasets_with_ties": int(scores.nunique(axis=1).lt(k).sum()),
        "tie_adjusted_friedman": False,
        "friedman": float(q),
        "friedman_p": float(chi2.sf(q, k - 1)),
        "iman_davenport": statistic,
        "perfect_order": statistic is None,
        "iman_p": 0.0 if statistic is None else float(f.sf(statistic, k - 1, (k - 1) * (n - 1))),
        "se": se,
        "cd": cd,
        "clique_indices": spans,
        "posthoc": posthoc,
    }


def _cd(ax: plt.Axes, info: dict, ref: str, look: Look) -> None:
    """Link average ranks to the two ordered label columns."""
    ranks = list(info["ranks"].items())
    k = len(ranks)
    half = (k + 1) // 2
    groups = info["clique_indices"]
    start = 2.1 + 0.48 * len(groups)
    margin = max(1.25, 0.19 * k)
    ax.set(xlim=(1 - margin, k + margin), ylim=(start + half - 0.2, -1.45))
    ax.axis("off")
    ink = look.spec["ink"]
    font = look.spec["font_size"] * 0.76
    ax.hlines(0, 1, k, color=ink, linewidth=1)
    for tick in range(1, k + 1):
        ax.vlines(tick, -0.11, 0.11, color=ink, lw=0.7)
        ax.text(tick, -0.23, str(tick), ha="center", va="bottom", fontsize=font * 0.86)
    ax.text((k + 1) / 2, -0.96, "Average rank (lower is better)", ha="center", fontsize=font)
    end = min(k, 1 + info["cd"])
    ax.plot([1, 1, end, end], [0.47, 0.7, 0.7, 0.47], color=look.color(1), lw=1.1)
    ax.text((1 + end) / 2, 0.79, f"CD = {info['cd']:.2f}", va="top", ha="center", fontsize=font)
    for j, (lo, hi) in enumerate(groups):
        ax.hlines(1.48 + 0.48 * j, ranks[lo][1], ranks[hi][1], color=ink, lw=1.7)
    for j, (name, v) in enumerate(ranks):
        left = j < half
        x, y = (1 - margin * 0.11 if left else k + margin * 0.11), start + (j if left else j - half)
        ax.plot([v, v, x], [0, y, y], color=look.spec["muted"], lw=0.64, zorder=0)
        ax.text(
            x,
            y,
            f"{v:.2f} {name} " if left else f" {name} {v:.2f}",
            va="center",
            ha="right" if left else "left",
            fontsize=font,
            color=look.color(0) if name == ref else ink,
            weight="bold" if name == ref else "normal",
        )


def plot_significance(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render Nemenyi groups and the distinct family of control comparisons."""
    info = inference(frame, ref)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, max(4.4, 0.205 * info["methods"] + 1.1)))
    fig.subplots_adjust(left=0.023, right=0.99, bottom=0.2, top=0.98, wspace=0.23)
    _cd(a, info, ref, look)
    rows = info["posthoc"]
    x = np.array([v["difference"] for v in rows.values()])
    ys = np.arange(len(rows))
    span = max(0.5, float(np.ptp(np.r_[x, 0.0])))
    b.axvline(0, color=look.spec["ink"], lw=0.85)
    b.hlines(ys, 0, x, color="#B8B8B8", lw=0.85)
    if look.spec["grid"]:
        b.grid(axis="x")
    for y, (name, item) in enumerate(rows.items()):
        value = x[y]
        label_color = look.color(0) if item["reject"] else look.color(2)
        b.scatter(value, y, c=label_color, edgecolors="black", linewidths=0.35, s=22, zorder=3)
        direction = 1 if value >= 0 else -1
        b.text(
            value + direction * 0.026 * span,
            y,
            f"{item['holm']:.3e}",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize="small",
            color=look.spec["ink"] if item["reject"] else look.spec["muted"],
        )
    b.set_yticks(ys, list(rows), fontsize="small")
    b.set(
        xlim=(min(0, x.min()) - 0.19 * span, max(0, x.max()) + 0.2 * span),
        ylim=(len(rows) - 0.3, -0.7),
    )
    key = [
        Line2D([], [], marker="o", markersize=4, ls="", color=look.color(i), label=label)
        for i, label in [(0, "Holm adjusted p < 0.05"), (2, "Holm adjusted p ≥ 0.05")]
    ]
    key.append(Line2D([], [], color="#B8B8B8", label="Rank difference"))
    b.legend(
        handles=key,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.065),
        fontsize="small",
        columnspacing=1,
    )
    for ax, label in [
        (a, "(a) Critical Difference diagram on G-mean"),
        (b, "(b) Holm post-hoc comparison on G-mean"),
    ]:
        fig.text(
            (ax.get_position().x0 + ax.get_position().x1) / 2,
            0.025,
            label,
            ha="center",
            fontsize="large",
        )
    note = (
        f"对 {info['datasets']} 个配对数据集的 G-mean 计算平均秩（越低越好）。"
        f"（a）Nemenyi 临界差及未检出差异的组；（b）各方法相对 {ref} 的平均秩差和双侧 Holm 校正 p 值，线段不是置信区间。"
    )
    if info["iman_p"] >= 0.05:
        note += "整体 Iman–Davenport 检验未达显著，事后比较仅作描述。"
    return fig, note, info


def plot_sensitivity(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Aggregate paired dataset scores, not folds or trial-level residuals."""
    d = validate(frame, "dataset target_ir# metric value#")
    complete(d, "dataset target_ir metric")
    unit(d.value)
    metrics = ["AUC", "G-mean", "F1"]
    require(set(d.metric) == set(metrics), "Expected AUC, G-mean and F1")
    n = d.dataset.nunique()
    x = np.sort(d.target_ir.unique())
    require(
        n >= 2 and len(x) >= 2 and x.min() > 0 and x.min() == 1,
        "Need >=2 datasets, positive target_ir and baseline 1",
    )
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(7.4, 5.7), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]}
    )
    fig.subplots_adjust(hspace=0.08, left=0.119, right=0.985, top=0.905, bottom=0.092)
    for ax in (a, b):
        frame_axes(ax, look, True)
        ax.tick_params(direction="in", top=True, right=True)
    b.axhline(0, color=look.spec["muted"], lw=0.72, ls="--")
    summary = {}
    ymin, ymax, delta_limit = 1.0, 0.0, 1.0
    for i, metric in enumerate(metrics):
        table = d[d.metric == metric].groupby("target_ir").value.agg(["mean", "std"]).reindex(x)
        m, sd = table.to_numpy().T
        delta = 100 * (m - m[x == 1][0])
        best = int(np.argmax(m))
        style = stroke(look, i, metric, marker=("o", "s", "^")[i], line=("-", "--", "-.")[i])
        low, high = np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1)
        ymin, ymax = min(ymin, low.min()), max(ymax, high.max())
        delta_limit = max(delta_limit, 1.18 * abs(delta).max())
        a.fill_between(
            x, low, high, color=style["color"], alpha=look.spec["band_alpha"] * 0.6154, lw=0
        )

        a.errorbar(
            x,
            m,
            yerr=sd,
            fmt="none",
            ecolor=style["color"],
            capsize=2.4,
            elinewidth=0.8,
            capthick=0.8,
            alpha=0.48,
        )
        a.plot(
            x,
            m,
            **style,
            label=metric,
            mfc="white",
            ms=look.spec["marker_size"] * 1.5,
            lw=look.spec["line_width"] * 1.4,
            mew=1.25,
        )
        a.plot(
            x[best],
            m[best],
            marker=style["marker"],
            mfc=style["color"],
            mec=look.spec["ink"],
            mew=0.7,
            ms=look.spec["marker_size"] * 1.65,
            zorder=5,
        )
        b.plot(
            x,
            delta,
            **style,
            mfc="white",
            lw=look.spec["line_width"],
            ms=look.spec["marker_size"] * 1.2,
        )
        summary[metric] = {
            "mean": m.tolist(),
            "dataset_sd": sd.tolist(),
            "delta_pp": delta.tolist(),
            "best_target": float(x[best]),
            "tied_maxima": x[m == m[best]].tolist(),
        }
    a.set_ylabel("Mean metric value")
    a.yaxis.set_major_locator(MaxNLocator(6))
    a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ymin, ymax = max(0.0, ymin - 0.03), min(1.01, ymax + 0.03)
    if ymax - ymin < 0.15:
        center = (ymin + ymax) / 2
        ymin, ymax = max(0.0, center - 0.075), min(1.01, center + 0.075)
    a.set_ylim(ymin, ymax)
    box = dict(facecolor="white", edgecolor="#777777", linewidth=0.55, pad=1.7)
    bests = " | ".join(f"{key}={v['best_target']:g}" for key, v in summary.items())
    a.text(
        0.99,
        0.978,
        "Best target_ir: " + bests,
        ha="right",
        va="top",
        transform=a.transAxes,
        fontsize="small",
        bbox=box,
    )
    a.text(
        0.012,
        0.025,
        f"Shading/error bars: mean ± 1 dataset SD (n={n})",
        transform=a.transAxes,
        fontsize="small",
        bbox=dict(fc="white", ec="none", pad=1),
    )
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor=look.spec["ink"],
        borderpad=0.32,
        handlelength=3,
    )
    b.set(xlabel="target_ir", xticks=x, ylabel="Change from\ntarget_ir = 1 (p.p.)")
    b.yaxis.set_major_formatter(FormatStrFormatter("%+.1f"))
    b.set_ylim(-delta_limit, delta_limit)
    return (
        fig,
        (
            f"各 target_ir 下 {n} 个数据集的等权均值及样本标准差（色带截在 [0,1]，误差棒显示范围受坐标轴限制）；"
            "实心点表示该指标最大均值的首个位置，下方为相对 target_ir=1 的百分点变化。"
        ),
        {
            "target_ir": x.tolist(),
            "datasets": n,
            "baseline": 1,
            "ddof": 1,
            "band_display_clip": [0, 1],
            "metrics": summary,
        },
    )
