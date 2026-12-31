"""TSB-AD: split rankings within series from rankings of average scores."""

from __future__ import annotations

import math
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

from .data import grid, require, unit, validate
from .panels import constant, frame_axes, integers
from .style import Look


def _benchmarks(frame: pd.DataFrame, groups: bool) -> dict[str, pd.DataFrame]:
    """Point and sequence membership are flags, not a mutually exclusive taxonomy."""
    if not groups:
        d = validate(frame, "dataset series method vus_pr#", "dataset series method")
        unit(d.vus_pr)
        require(d.dataset.nunique() == 2, "Provide the two benchmark panels separately")
        return {
            name: grid(block, "series", "method", "vus_pr")
            for name, block in d.groupby("dataset", sort=False)
        }
    d = validate(
        frame, "series method point_event# sequence_event# events# vus_pr#", "series method"
    )
    unit(d.vus_pr)
    integers(d.events, 1)
    for col in ("point_event", "sequence_event", "events"):
        constant(d, "series", col)
    flag = d[["point_event", "sequence_event"]]
    total = flag.sum(axis=1)
    require(
        flag.isin([0, 1]).all().all() and total.between(1, d.events).all(),
        "Each series needs at least one type, with enough events for both flags",
    )
    matrix = grid(d, "series", "method", "vus_pr")
    tags = d.drop_duplicates("series").set_index("series").loc[matrix.index]
    return {
        "Point": matrix.loc[tags.point_event == 1],
        "Sequence": matrix.loc[tags.sequence_event == 1],
        "Single": matrix.loc[tags.events == 1],
        "Multiple": matrix.loc[tags.events > 1],
    }


def _score_panel(matrix: pd.DataFrame) -> dict:
    """Keep all series in the averages even if boxplot fliers are not shown."""
    n, k = matrix.shape
    require(n >= 3 and 3 <= k <= 35, "Each panel needs 3 or more series and 3-35 paired methods")
    score_order = matrix.mean().sort_values(ascending=False, kind="stable")
    ranked = matrix.rank(axis=1, method="average", ascending=False)
    mean_ranks = ranked.mean().sort_values(kind="stable")
    return {
        "n": n,
        "series": matrix.index.tolist(),
        "scores": score_order.to_dict(),
        "ranks": mean_ranks.to_dict(),
        "ties": int((matrix.nunique(axis=1) < k).sum()),
        "distributions": {name: matrix[name].tolist() for name in score_order.index},
    }


def _add_tests(stats: dict, matrix: pd.DataFrame) -> None:
    """Compute a Friedman test and maximal intervals of all-pairs non-rejections."""
    n, k = matrix.shape
    require((matrix.nunique(axis=1) > 1).any(), "All methods tied in every series")
    omnibus = friedmanchisquare(*matrix.to_numpy().T)
    cd = float(studentized_range.ppf(0.95, k, np.inf) * math.sqrt(k * (k + 1) / (12 * n)))
    ranks = np.array(list(stats["ranks"].values()))
    groups = []
    for i, x in enumerate(ranks):
        j = int(np.searchsorted(ranks, x + cd, side="right") - 1)
        if j > i and (not groups or j > groups[-1][1]):
            groups.append([i, j])
    stats.update(
        {
            "alpha": 0.05,
            "statistic": float(omnibus.statistic),
            "p": float(omnibus.pvalue),
            "cd": cd,
            "groups": groups,
            "posthoc_exploratory": bool(omnibus.pvalue >= 0.05),
        }
    )


def benchmark_summary(frame: pd.DataFrame, kind: str) -> dict:
    """Evaluate full method pools before choosing how many boxes will be shown."""
    matrices = _benchmarks(frame, kind == "series_groups")
    panels = {}
    for name, matrix in matrices.items():
        stats = _score_panel(matrix)
        if kind != "series_leaders":
            _add_tests(stats, matrix)
        panels[name] = stats
    info = {"panels": panels, "box_whiskers_iqr": 1.5, "show_fliers": False}
    if kind == "series_groups":
        overlap = set(panels["Point"]["series"]) & set(panels["Sequence"]["series"])
        info["both_types"] = len(overlap)
    return info


def _boxes(ax: plt.Axes, stats: dict, look: Look, limit: int = 35) -> None:
    """Use the paper's dashed means and solid medians, in score order."""
    names = list(stats["scores"])[:limit]
    box = ax.boxplot(
        [stats["distributions"][name] for name in names],
        widths=0.78,
        showmeans=True,
        meanline=True,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        meanprops={"color": look.spec["ink"], "linestyle": "--", "linewidth": 0.91},
        medianprops={"color": look.spec["ink"], "linestyle": "-", "linewidth": 0.79},
        boxprops={"edgecolor": look.spec["ink"], "linewidth": 0.55},
        whiskerprops={"color": look.spec["muted"], "linewidth": 0.65},
        capprops={"color": look.spec["muted"], "linewidth": 0.65},
    )
    ramp = LinearSegmentedColormap.from_list("ordered", look.colors)
    for patch, name, frac in zip(box["boxes"], names, np.linspace(0, 1, len(names))):
        color = look.spec["series"].get(name, {}).get("color", ramp(frac))
        patch.set_facecolor(color)
        patch.set_alpha(0.88)
    ax.set_xticks(np.arange(len(names)) + 1, names, rotation=90, fontsize="x-small")
    ax.set(ylim=(-0.035, 1.04), ylabel="VUS-PR")
    ax.tick_params(axis="x", length=2)
    frame_axes(ax, look)


def _rank_axis(ax: plt.Axes, name: str, stats: dict, look: Look) -> None:
    """Draw decreasing average ranks with the best method on the right."""
    order = list(stats["ranks"].items())
    k = len(order)
    half = (k + 1) // 2
    groups = stats["groups"]
    start = 1.3 + 0.34 * len(groups)
    ink = look.spec["ink"]
    margin = (k - 1) * 0.31
    ax.set(xlim=(k + margin, 1 - margin), ylim=(start + half - 0.23, -1.33))
    ax.set_axis_off()
    ax.set_title(f"{name}   (n = {stats['n']})", fontsize="small", pad=2)
    ax.hlines(0, 1, k, color=ink, lw=0.67)
    for tick in range(1, k + 1):
        ax.vlines(tick, -0.18, 0, color=ink, lw=0.52)
        ax.text(tick, -0.22, str(tick), ha="center", va="bottom", fontsize="xx-small")
    for j, (lo, hi) in enumerate(groups):
        ax.hlines(0.35 + j * 0.34, order[lo][1], order[hi][1], color=ink, lw=1.3, zorder=3)
    for i, (method, rank) in enumerate(order):
        # Alternate sides only once, so label connectors never cross.
        right = i < half
        target = 0.95 if right else k + 0.05
        y = start + (i if right else k - 1 - i)
        ax.plot([rank, rank, target], [0, y, y], color=ink, lw=0.55, zorder=1)
        ax.text(
            target,
            y,
            (" " + method if right else method + " "),
            va="center",
            ha="left" if right else "right",
            fontsize="x-small",
        )


def plot_series_ranking(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render either both benchmarks or the four overlapping type comparisons."""
    stats = benchmark_summary(frame, kind)
    report = stats["panels"]
    maximum = max(len(p["scores"]) for p in report.values())
    rows = len(report) // 2
    height = max(1.71, 0.20 * math.ceil(maximum / 2) + 0.71)
    width = max(4.5, 0.214 * maximum)
    fig = plt.figure(figsize=(width * 2, (height + 3.29) * rows), layout="constrained")
    grid_spec = fig.add_gridspec(rows * 2, 2, height_ratios=[height, 3.25] * rows)
    for i, (name, info) in enumerate(report.items()):
        r, c = divmod(i, 2)
        _rank_axis(fig.add_subplot(grid_spec[2 * r, c]), name, info, look)
        _boxes(fig.add_subplot(grid_spec[2 * r + 1, c]), info, look)
    scope = (
        f"点异常和序列异常按标记分别纳入，{stats['both_types']} 条序列同时出现；"
        "单次与多次按事件数互斥划分。"
        if rows == 2
        else "两组序列和方法池各自计算。"
    )
    return (
        fig,
        (
            scope + "上为逐序列按 VUS-PR 降序取并列平均秩后再平均，最优在右。"
            "Friedman 检验后按 Nemenyi 临界差连接未检出差异的组，采用 0.05 的实现约定。"
            "总体未拒绝时连线仅供探索，相关序列或多重分组也会影响推断。"
            "下按平均分降序。虚线均值、实线中位数，箱须为 1.5 倍四分位距内的极值。"
            "离群点不单画但参与计算，未见差异不等于等效。"
        ),
        stats,
    )


def plot_series_leaders(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Pair each top-12 boxplot with a mean-score ranking, not a mean-rank diagram."""
    stats = benchmark_summary(frame, kind)
    fig = plt.figure(figsize=(11.1, 3.89), layout="constrained")
    grid_spec = fig.add_gridspec(1, 4, width_ratios=[2.25, 1, 2.25, 1])
    for i, (name, info) in enumerate(stats["panels"].items()):
        ax = fig.add_subplot(grid_spec[0, 2 * i])
        _boxes(ax, info, look, 12)
        ax.set_title(f"{name}   (n = {info['n']})", fontsize="small")
        labels = fig.add_subplot(grid_spec[0, 2 * i + 1])
        labels.axis("off")
        top = list(info["scores"])[:12]
        labels.set(xlim=(0, 1), ylim=(len(top) + 0.6, -0.71))
        labels.text(0.5, -0.42, "VUS-PR ranking", fontsize="small", ha="center", weight="bold")
        labels.hlines([0.08, len(top) + 0.08], 0.01, 0.99, lw=0.8, color=look.spec["ink"])
        ranks = pd.Series(info["scores"]).rank(method="min", ascending=False)
        for j, method in enumerate(top):
            rank = int(ranks.at[method])
            style = {
                "va": "center",
                "fontsize": "x-small",
                "weight": "bold" if rank <= 3 else "normal",
            }
            labels.text(0.12, j + 0.57, str(rank), ha="right", **style)
            labels.text(0.2, j + 0.57, method, ha="left", **style)
    return (
        fig,
        (
            "每个基准按序列等权平均 VUS-PR 排列，只显示前十二名或全部较少的方法。"
            "同分同名次，截断处完全相同按输入顺序显示，审计保留全体。虚线为均值，实线为中位数。"
            "箱须为 1.5 倍四分位距内极值，离群点只隐藏不剔除。此顺序不是逐序列平均秩。"
        ),
        stats,
    )
