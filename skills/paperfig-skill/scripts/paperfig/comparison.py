"""Paired comparisons, rank-based inference and ablation effects."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.stats import friedmanchisquare, norm, rankdata, studentized_range

from .data import paired_scores, require, validate
from .layout import legend, panel
from .style import Look, cell_text


def holm_adjust(raw: np.ndarray) -> np.ndarray:
    """Return Holm step-down adjusted probabilities in original order."""
    order = np.argsort(raw)
    result = np.empty(len(raw))
    result[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)))
    return result


def plot_ranks(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show descriptive ranks or two distinct families of post-hoc comparisons."""
    point_scale = (look.spec["marker_size"] / 4) ** 2
    t = paired_scores(frame)
    n, k = t.shape
    ranks = rankdata(-t.to_numpy(), axis=1, method="average")
    mean_rank = pd.Series(ranks.mean(axis=0), index=t.columns).sort_values()
    info = {"n_datasets": n, "mean_ranks": mean_rank.to_dict()}
    if kind == "rankmap":
        fig, ax = plt.subplots(
            figsize=(max(4.8, 2 + 0.49 * k), max(2.7, 1.6 + 0.23 * n)), layout="constrained"
        )
        values = pd.DataFrame(ranks, columns=t.columns)[mean_rank.index].to_numpy()
        cmap = look.heatmap(reverse=True)
        image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=1, vmax=k)
        ax.set_xticks(range(k), mean_rank.index, rotation=40, ha="right")
        ax.set_yticks(range(n), t.index)
        for (row, col), val in np.ndenumerate(values):
            ax.text(
                col,
                row,
                f"{val:g}",
                ha="center",
                va="center",
                color=cell_text(cmap(image.norm(val))),
                fontsize="small",
            )
        fig.colorbar(image, ax=ax, label="Rank (1 = best)", shrink=0.71)
        return (
            fig,
            f"{n} 个数据集上 {k} 个方法的组内秩，得分越高秩越小，并列取平均。列按平均秩排序。",
            info,
        )

    require(k >= 3, "Friedman comparisons require at least three methods")
    require((t.nunique(axis=1) > 1).any(), "All scores tied")
    statistic, p_global = friedmanchisquare(*t.to_numpy().T)
    info.update(
        friedman=float(statistic),
        friedman_p=float(p_global),
        ties=bool((t.nunique(axis=1) < k).any()),
        alpha=0.05,
    )
    note = (
        f"{n} 个数据集，{k} 种方法。以数据集为区组，得分越高秩越小，并列取平均。"
        f"Friedman 渐近检验 p = {p_global:.3g}。"
    )
    if p_global >= 0.05:
        note += "总体未拒绝，以下事后比较仅作探索。"
    if info["ties"] or n < 10 or k < 7:
        note += "小样本、方法数少或并列秩会影响近似检验，正式推断前需核查。"
    se = math.sqrt(k * (k + 1) / (6 * n))
    height = max(2.4, k * 0.23 + 1.0)
    fig, ax = plt.subplots(figsize=(7.15, height), layout="constrained")
    ax.grid(look.spec["grid"], axis="x")
    if kind == "cd":
        cd = float(studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2) * se)
        info["nemenyi_cd"] = cd
        r = mean_rank.to_numpy()
        # Only maximal contiguous groups with every pair within the CD.
        spans = []
        for start in range(k):
            end = int(np.searchsorted(r, r[start] + cd, side="right") - 1)
            if end > start and (not spans or spans[-1][1] < end):
                spans.append((start, end))
        groups = [list(mean_rank.index[a : b + 1]) for a, b in spans]
        info["non_rejected_groups"] = groups
        fig.set_figheight(height + 0.15 * len(spans))
        y = np.arange(k)
        ax.hlines(y, 1, r, color=look.spec["grid_color"], lw=look.spec["line_width"] * 0.75)
        ax.scatter(r, y, color=look.colors[0], s=20 * point_scale, zorder=4)
        for i, (a, b) in enumerate(spans):
            yy = -1 - i * 0.62
            ax.plot(
                [r[a], r[b]], [yy, yy], color=look.spec["ink"], lw=2.8, marker="|", markersize=5
            )
            ax.vlines([r[a], r[b]], yy, [a, b], color=look.spec["muted"], ls=":", lw=0.65)
        ax.set_yticks(y, [f"{key}   {val:.2f}" for key, val in mean_rank.items()])
        ax.set_xlim(0.85, k + 0.15)
        ax.set_ylim(k - 0.45, -1 - max(len(spans), 1) * 0.62)
        ax.set_xticks(range(1, k + 1))
        ax.set_xlabel(f"Mean rank (1 = best)     Nemenyi CD = {cd:.2f}")
        note += (
            f"Nemenyi 全配对临界差为 {cd:.3f}（α = 0.05）。"
            "上方粗线连接未检出差异的秩区间，不能推断等效。"
        )
    else:
        require(ref in t.columns, "Specify a control method using --reference")
        diff = mean_rank.drop(ref) - mean_rank[ref]
        raw = norm.sf(np.abs(diff.to_numpy()) / se) * 2
        adj = holm_adjust(raw)
        info["holm"] = {}
        for i, (name, delta) in enumerate(diff.items()):
            passed = adj[i] < 0.05 and p_global < 0.05
            color = look.colors[0] if passed else look.spec["muted"]
            ax.plot([0, delta], [i, i], color=color, lw=look.spec["line_width"] * 0.75)
            ax.scatter(delta, i, s=21 * point_scale, color=color, marker="D" if passed else "o")
            ax.text(1.02, i, f"{adj[i]:.3g}", va="center", transform=ax.get_yaxis_transform())
            info["holm"][name] = dict(
                rank_delta=float(delta), p=float(raw[i]), adjusted_p=float(adj[i])
            )
        ax.text(1.02, 1.02, "Holm p", transform=ax.transAxes)
        ax.axvline(0, color=look.spec["ink"], ls="--", lw=0.8)
        ax.set_yticks(range(k - 1), diff.index)
        ax.set_ylim(k - 1.45, -0.55)
        ax.set_xlabel(f"Mean rank difference (method minus {ref})")
        note += (
            f"以 {ref} 为对照，点为方法平均秩减对照平均秩。"
            f"线段从零至点，右列为 {k - 1} 个双侧秩差正态近似检验经 Holm 校正的 p 值。"
            "仅总体与校正检验均通过 0.05 阈值时标为菱形。"
        )
    return fig, note, info


def plot_ablation(frame: pd.DataFrame, _kind: str, ref: str, look: Look) -> tuple:
    """Plot full-minus-variant deltas by dataset and metric."""
    point_scale = (look.spec["marker_size"] / 4) ** 2
    d = validate(frame, "metric dataset method value#", "metric dataset method")
    metrics = d.metric.unique()
    require(1 <= len(metrics) <= 4, "Use up to 4 metrics")
    labels = list(d.dataset.unique())
    variants = [m for m in d.method.unique() if m != ref]
    require(ref in d.method.values and 1 <= len(variants) <= 5, "Set --reference to full model")
    strokes = look.series(variants)
    fig, axes = plt.subplots(
        1,
        len(metrics),
        sharey=True,
        squeeze=False,
        figsize=(max(4.5, 2.0 + 1.85 * len(metrics)), max(2.9, 1.15 + len(labels) * 0.241)),
        layout="constrained",
    )
    info = {}
    for i, (metric, ax) in enumerate(zip(metrics, axes.flat)):
        t = paired_scores(d[d.metric == metric])
        require(
            set(labels) == set(t.index) and set(variants + [ref]) == set(t.columns),
            "All metrics require the same methods and datasets",
        )
        t = t.loc[labels]
        info[metric] = {}
        ax.axvline(0, lw=look.spec["line_width"] * 0.65, color=look.spec["muted"], ls="--")
        for j, name in enumerate(variants):
            delta = (t[ref] - t[name]) * 100
            y = np.arange(len(labels)) + (j - (len(variants) - 1) / 2) * 0.65 / len(variants)
            ax.hlines(y, 0, delta, color=strokes[name]["color"], lw=look.spec["line_width"] * 0.65)
            ax.scatter(
                delta,
                y,
                marker=strokes[name]["marker"],
                color=strokes[name]["color"],
                s=13 * point_scale,
                label=f"{ref} − {name}",
                zorder=3,
            )
            info[metric][name] = {
                "mean_pp": float(delta.mean()),
                "wins_ties_losses": [
                    int((delta > 0).sum()),
                    int((delta == 0).sum()),
                    int((delta < 0).sum()),
                ],
            }
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.45, -0.55)
        ax.grid(look.spec["grid"], axis="y")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Difference (pp)")
        panel(ax, i, metric)
    legend(fig, look, *axes[0, 0].get_legend_handles_labels(), ncols=min(len(variants), 3))
    return (
        fig,
        (
            f"以 {ref} 为完整方法，在 {len(labels)} 个数据集上分别减去各消融版本。"
            "横轴为百分点，正值表示完整方法得分更高。各面板横轴范围独立，虚线为零差值。"
        ),
        info,
    )
