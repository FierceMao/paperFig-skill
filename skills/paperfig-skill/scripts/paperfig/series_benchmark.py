"""TSB-AD diagnostics on precomputed, paired VUS-PR scores."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon

from .data import require, unit, validate
from .event_ranges import continuous, intervals
from .layout import log_ticks
from .panels import complete, constant, integers, panels, frame_axes
from .style import Look


def ratio_summary(frame: pd.DataFrame) -> dict:
    """Display log10 prevalence but measure Pearson r on untransformed prevalence."""
    d = validate(frame, "series method steps# anomaly_steps# vus_pr#", "series method")
    complete(d, "series method")
    for key in ("steps", "anomaly_steps"):
        integers(d[key], 1)
        constant(d, "series", key)
    unit(d.vus_pr)
    require((d.anomaly_steps < d.steps).all(), "Each series must contain both classes")
    require(
        d.series.nunique() >= 3 and 1 <= d.method.nunique() <= 35,
        "Use at least three series and at most 35 methods in one benchmark",
    )
    sizes = d.drop_duplicates("series").set_index("series")
    ratio = sizes.anomaly_steps / sizes.steps
    require(ratio.nunique() > 1, "No correlation at a constant anomaly ratio")
    scores = d.pivot(index="series", columns="method", values="vus_pr").loc[sizes.index]
    order = scores.mean().sort_values(ascending=False, kind="stable")
    methods = {}
    for name, mean in order.items():
        values = scores[name]
        require(values.nunique() > 1, f"No correlation for constant scores: {name}")
        methods[name] = {
            "mean": float(mean),
            "vus_pr": values.tolist(),
            "pearson": float(pearsonr(ratio, values).statistic),
            "pearson_log_diagnostic": float(pearsonr(np.log10(ratio), values).statistic),
        }
    return {
        "series": ratio.index.tolist(),
        "ratio": ratio.tolist(),
        "log10_ratio": np.log10(ratio).tolist(),
        "methods": methods,
        "correlation_input": "untransformed fraction",
    }


def plot_ratio_scores(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use a shared score scale and preserve points under the PCC annotation."""
    stats = ratio_summary(frame)
    n = len(stats["methods"])
    fig, axes = panels(n, 5, (2.38 if n > 2 else 3.1, 1.67 if n > 2 else 2.3), look)
    cmap = (
        LinearSegmentedColormap.from_list("anomaly", ["#d2e5f2", *look.colors])
        if look.source_colors(kind)
        else look.heatmap()
    )
    x = np.array(stats["log10_ratio"])
    for ax, (name, data) in zip(axes, stats["methods"].items()):
        values = np.array(data["vus_pr"])
        ax.scatter(
            x,
            values,
            s=look.spec["marker_size"] ** 2 * 0.72,
            c=values,
            cmap=cmap,
            vmin=0,
            vmax=1,
            edgecolors="none",
            alpha=0.88,
        )
        ax.set_title(name, fontsize="small")
        ax.set_xlim(x.min() - 0.045 * np.ptp(x), x.max() + 0.045 * np.ptp(x))
        ax.set_ylim(-0.035, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize="x-small")
        side = (
            "left"
            if np.count_nonzero((x < x.mean()) & (values > 0.78))
            <= np.count_nonzero((x >= x.mean()) & (values > 0.78))
            else "right"
        )
        display = f"{data['pearson']:.2f}"
        ax.text(
            0.025 if side == "left" else 0.975,
            0.96,
            f"PCC: {'0.00' if display == '-0.00' else display}",
            transform=ax.transAxes,
            ha=side,
            va="top",
            fontsize="x-small",
            bbox={
                "facecolor": "white",
                "edgecolor": look.spec["muted"],
                "alpha": 0.83,
                "pad": 1.2,
                "lw": 0.4,
            },
        )
    fig.supxlabel("log10 (anomalous steps / total steps)", fontsize=look.spec["font_size"])
    fig.supylabel("VUS-PR", fontsize=look.spec["font_size"])
    return (
        fig,
        (
            f"每个面板为同一批 {len(x)} 条序列上的一种方法，按平均 VUS-PR 降序。"
            "横轴显示逐序列异常点比例的常用对数；纵轴和点的颜色均编码 VUS-PR。"
            "PCC 是原始比例与分数的 Pearson 相关，不是横轴变换后的相关。"
            "点代表序列而非时刻，相关性不能归因于单独改变异常比例。"
        ),
        stats,
    )


def pair_summary(frame: pd.DataFrame) -> dict:
    """Test the prespecified direction, retaining a separate two-sided audit value."""
    d = validate(frame, "series baseline candidate baseline_vus# candidate_vus#", "series")
    for key in ("baseline", "candidate"):
        require(d[key].nunique() == 1, "Use one ordered comparison only")
        unit(d[key + "_vus"])
    require(
        len(d) >= 3 and (d.baseline != d.candidate).all(),
        "At least three paired series and two distinct methods are required",
    )
    diff = d.candidate_vus.to_numpy() - d.baseline_vus.to_numpy()
    require(np.any(diff != 0), "Wilcoxon is undefined for an all-zero difference vector")
    tests = {}
    for side in ("greater", "two-sided"):
        result = wilcoxon(
            diff, alternative=side, method="auto", zero_method="wilcox", correction=False
        )
        tests[side] = {"statistic": float(result.statistic), "p": float(result.pvalue)}
    return {
        "n": len(d),
        "baseline": d.baseline.iloc[0],
        "candidate": d.candidate.iloc[0],
        "wins": int(np.sum(diff > 0)),
        "ties": int(np.sum(diff == 0)),
        "losses": int(np.sum(diff < 0)),
        "median_delta": float(np.median(diff)),
        "mean_delta": float(diff.mean()),
        "delta": "candidate minus baseline",
        "wilcoxon": tests,
        "zero_method": "wilcox",
        "correction": False,
        "method": "auto",
        "series": d.series.tolist(),
        "baseline_vus": d.baseline_vus.tolist(),
        "candidate_vus": d.candidate_vus.tolist(),
    }


def plot_vus_pair(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Rebuild the paired panel only; individual time series cannot be inferred."""
    stats = pair_summary(frame)
    fig, ax = plt.subplots(figsize=(4.1, 3.28), layout="constrained")
    frame_axes(ax, look)
    ax.fill_between([0, 1], [0, 1], [1, 1], color=look.color(1), alpha=0.49)
    ax.plot([0, 1], [0, 1], ls="--", lw=1.22, color=look.color(2))
    ax.scatter(
        stats["baseline_vus"],
        stats["candidate_vus"],
        s=look.spec["marker_size"] ** 2,
        color=look.color(0),
        alpha=0.87,
    )
    ax.set(
        xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel=stats["baseline"], ylabel=stats["candidate"]
    )
    p = stats["wilcoxon"]["greater"]["p"]
    ax.text(
        0.97,
        0.115,
        f"One-sided p = {p:.3g}",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        bbox={"fc": "white", "ec": look.spec["muted"], "pad": 2, "alpha": 0.87, "lw": 0.5},
    )
    return (
        fig,
        (
            f"配对比较 {stats['n']} 条序列上的 VUS-PR，阴影表示纵轴方法得分更高。"
            f"胜、平、负为 {stats['wins']}、{stats['ties']}、{stats['losses']}。"
            "单侧 Wilcoxon 符号秩检验方向为纵轴减横轴大于零，剔除零差；审计另列双侧值。"
            "需要事先指定方向、独立配对及对称差值假设。同一来源的相关序列可能影响推断。"
            "只对应图 16 左侧，不推算右侧原始信号和异常分数。"
        ),
        stats,
    )


def plot_series_runtime(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Average seconds before applying a log display, retaining device metadata."""
    d = validate(frame, "dataset series method device seconds#", "dataset series method")
    require(
        d.dataset.nunique() == 2 and (d.seconds > 0).all(),
        "Use two benchmarks and positive durations",
    )
    stats = {}
    for name, block in d.groupby("dataset", sort=False):
        complete(block, "series method")
        constant(block, "method", "device")
        require(2 <= block.method.nunique() <= 35, "Use 2-35 methods")
        means = block.groupby("method").seconds.mean().sort_values(kind="stable")
        stats[name] = {
            "n": int(block.series.nunique()),
            "seconds": means.to_dict(),
            "device": block.drop_duplicates("method").set_index("method").device.to_dict(),
        }
    k = max(len(r["seconds"]) for r in stats.values())
    fig, axes = panels(2, 2, (max(3.66, 0.204 * k), 3.47), look)
    ramp = LinearSegmentedColormap.from_list("runtime", look.colors)
    for ax, (name, result) in zip(axes, stats.items()):
        labels = list(result["seconds"])
        values = np.array(list(result["seconds"].values()))
        baseline = values.min() * 0.62
        x = np.arange(len(values))
        colors = [
            look.spec["series"].get(m, {}).get("color", ramp(t))
            for m, t in zip(labels, np.linspace(0, 1, len(values)))
        ]
        ax.bar(x, values - baseline, bottom=baseline, color=colors, width=0.78)
        ax.set_yscale("log")
        log_ticks(ax.yaxis, dense=values.max() / values.min() < 10)
        ax.set_ylim(baseline, values.max() * 1.48)
        ax.set_xticks(x, labels, rotation=90, fontsize="x-small")
        ax.set_ylabel("Average runtime (seconds)")
        ax.set_title(name, fontsize="small")
        ax.grid(look.spec["grid"], axis="y")
    return (
        fig,
        (
            "两个基准各自按逐序列耗时的算术平均数升序排列，纵轴为对数秒数。"
            "每个方法在同一基准须覆盖相同序列。原文统计方法通常单 CPU 进程，"
            "神经网络和基础模型可用单 GPU；设备与计时范围不同，不能当作同硬件加速比。"
        ),
        stats,
    )


def plot_series_examples(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use one prespecified channel per time series, and never connect across gaps."""
    d = validate(frame, "dataset series channel step# value# truth#", "dataset step")
    constant(d, "dataset", "series")
    constant(d, "dataset", "channel")
    require(1 <= d.dataset.nunique() <= 24, "Choose one example per dataset, up to 24 panels")
    fig, axes = panels(d.dataset.nunique(), 4, (2.38, 1.01), look)
    results = {}
    for ax, (dataset, block) in zip(axes, d.groupby("dataset", sort=False)):
        block = continuous(block, "truth")
        x = block.step.to_numpy(int)
        values = block.value.to_numpy(float)
        events = intervals(block.truth.to_numpy())
        ax.plot(x, values, color=look.color(0), lw=0.59 * look.spec["line_width"])
        for i, j in events:
            if j - i == 1:
                ax.scatter(
                    x[i], values[i], s=look.spec["marker_size"] ** 2, color=look.color(1), zorder=3
                )
            else:
                ax.plot(x[i:j], values[i:j], color=look.color(1), lw=0.96 * look.spec["line_width"])
            if look.spec["palette"] == "mono":
                ax.axvspan(x[i] - 0.5, x[j - 1] + 0.5, facecolor=look.color(1), alpha=0.18)
        ax.set_title(dataset, fontsize="small", pad=2)
        ax.set(xticks=[], yticks=[], xlim=(x[0] - 0.5, x[-1] + 0.5))
        results[dataset] = {
            "series": block.series.iloc[0],
            "channel": block.channel.iloc[0],
            "n": len(block),
            "anomaly_steps": int(block.truth.sum()),
            "events": (events + x[0]).tolist(),
            "range": [float(values.min()), float(values.max())],
        }
    return (
        fig,
        (
            "每格一条序列的一个预先指定通道，异常区间以第二种颜色描出，"
            "孤立异常用实点，单色版另加底纹。横轴为样本次序，每格采用各自幅值范围。"
            "选段只示例异常形态，不代表整体占比或多变量检测结果。"
        ),
        {"panels": results, "events": "half-open"},
    )
