"""The two distinct critical-difference panels in Demsar (2006), Figure 1."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f, norm, studentized_range

from .data import grid, require, validate
from .style import Look


def rank_comparisons(frame: pd.DataFrame, ref: str) -> dict:
    """Use reported within-dataset midranks, not ties inferred from rounded AUCs."""
    d = validate(frame, "dataset method rank#", "dataset method")
    table = grid(d, "dataset", "method", "rank")
    n, k = table.shape
    require(3 <= k <= 18 and n >= 2 and ref in table, "Use a fixed control and 3–18 methods")
    require(
        np.allclose(table, table.rank(axis=1, method="average"), rtol=0, atol=1e-9),
        "Invalid ranks: use 1 for best and midranks for exact ties",
    )
    ranks = table.mean().sort_values(ascending=False, kind="stable")
    se = math.sqrt(k * (k + 1) / (6 * n))
    cd_all = float(studentized_range.ppf(0.90, k, np.inf) * se / math.sqrt(2))
    cd_control = float(norm.isf(0.05 / (2 * (k - 1))) * se)
    q = max(0.0, 12 * n / (k * (k + 1)) * (float(np.square(ranks).sum()) - k * (k + 1) ** 2 / 4))
    denominator = n * (k - 1) - q
    statistic = (n - 1) * q / denominator if denominator > 1e-12 else None
    omnibus = float(f.sf(statistic, k - 1, (k - 1) * (n - 1))) if statistic is not None else 0.0
    spans = []
    values = ranks.to_numpy()
    last = -1
    for i, start in enumerate(values):
        j = int(np.flatnonzero(start - values <= cd_all + 1e-12)[-1])
        if j > i and j > last:
            spans.append([i, j])
            last = j
    return {
        "datasets": n,
        "ranks": ranks.to_dict(),
        "se": se,
        "friedman_unadjusted": q,
        "iman_davenport": statistic,
        "perfect_order": statistic is None,
        "iman_p": omnibus,
        "nemenyi": {"alpha": 0.10, "cd": cd_all, "clique_indices": spans},
        "bonferroni_dunn": {
            "alpha": 0.05,
            "cd": cd_control,
            "control": ref,
            "outside": [
                name for name, value in ranks.items() if abs(value - ranks[ref]) > cd_control
            ],
        },
    }


def plot_posthoc(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw decreasing ranks from left to right and a two-sided control interval."""
    info = rank_comparisons(frame, ref)
    ranks = list(info["ranks"].items())
    k = len(ranks)
    cd = info["nemenyi"]["cd"]
    half = (k + 1) // 2
    groups = info["nemenyi"]["clique_indices"]
    center = info["ranks"][ref]
    radius = info["bonferroni_dunn"]["cd"]
    left = max(k, center + radius)
    right = min(1.0, center - radius, k - cd)
    margin = max(0.6, (k - 1) * 0.23)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(max(6.5, 0.58 * k), 3.2 + 0.42 * half + 0.135 * len(groups)),
        layout="constrained",
    )
    for row, ax in enumerate(axes):
        ax.axis("off")
        h = 0.49 + 0.25 * (0 if row else len(groups))
        ax.set(
            xlim=(left + margin, right - margin),
            ylim=(h + half * 0.49 + 0.38, -0.99 if not row else -0.55),
        )
        ax.hlines(0, k, 1, color=look.spec["ink"], lw=0.85)
        for tick in np.arange(1, k + 0.1, 0.5):
            ax.vlines(
                tick, -0.145 if tick.is_integer() else -0.08, 0, color=look.spec["ink"], lw=0.72
            )
            if tick.is_integer():
                ax.text(tick, -0.2, f"{tick:g}", ha="center", va="bottom")
        if not row:
            ax.hlines(-0.65, k, k - cd, color=look.color(1), lw=0.72)
            ax.vlines([k, k - cd], -0.70, -0.60, color=look.color(1), lw=0.65)
            ax.text(k - cd / 2, -0.695, "CD", ha="center", va="bottom")
            for j, (a, b) in enumerate(groups):
                ax.hlines(0.105 + j * 0.25, ranks[a][1], ranks[b][1], color=look.color(0), lw=2.25)
        else:
            ax.hlines(0, center - radius, center + radius, color=look.color(0), lw=2.6)
            ax.vlines([center - radius, center + radius], -0.1, 0.1, color=look.color(0), lw=1.2)
        for i, (name, value) in enumerate(ranks):
            first = i < half
            edge = left + 0.04 * margin if first else right - 0.04 * margin
            y = h + 0.49 * (i if first else i - half)
            ax.plot([value, value, edge], [0, y, y], color=look.spec["muted"], lw=0.58, zorder=0)
            ax.text(
                edge,
                y,
                name + " " if first else " " + name,
                va="center",
                ha="right" if first else "left",
                weight="bold" if row and name == ref else "normal",
            )
        ax.text(
            (left + right) / 2,
            h + 0.49 * half + 0.21,
            "(a) Nemenyi, α = 0.10" if not row else "(b) Bonferroni–Dunn, α = 0.05",
            ha="center",
        )
    return (
        fig,
        (
            "从左到右平均秩递减。上图按 Nemenyi 以 0.10 水平连接未超过临界差的组；"
            f"下图按 Bonferroni–Dunn 以 0.05 水平标出 {ref} 平均秩左右各一个临界差。"
            "先审查整体检验；未拒绝差异不能证明等效。"
        ),
        info,
    )
