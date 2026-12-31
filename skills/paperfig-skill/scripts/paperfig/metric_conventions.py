"""Worked metric counterexamples using declared labels and external matching."""

from __future__ import annotations

from math import fsum

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import integers, panels
from .style import Look, cell_text, lighten

# Presence of TP, FP, FN, left to right in Extended Data Fig. 2b.
PRESENCE = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0), (1, 1, 1))


def detection_metrics(tp: int, fp: int, fn: int) -> dict:
    """Compute F1 from counts even when precision or recall alone is undefined."""
    require(
        all(isinstance(v, (int, np.integer)) and v >= 0 for v in [tp, fp, fn]),
        "Counts must be nonnegative integers",
    )
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "ppv": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def plot_empty(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Make the eight presence patterns explicit rather than silently imputing NaN."""
    d = validate(frame, "tp# fp# fn#")
    fields = ["tp", "fp", "fn"]
    for field in fields:
        integers(d[field])
    mapping = {
        tuple(int(n > 0) for n in row): tuple(map(int, row))
        for row in d[fields].itertuples(index=False, name=None)
    }
    require(
        len(d) == 8 and set(mapping) == set(PRESENCE),
        "Need exactly one case per TP/FP/FN presence pattern",
    )
    fig, axes = panels(1, 1, (10.3, 4.02), look)
    ax = axes[0]
    ax.set(xlim=(-1.39, 8.04), ylim=(-0.04, 5.27))
    ax.set_axis_off()
    for i, s in enumerate(["Reference", "Prediction", "Sensitivity", "PPV", "F1"]):
        ax.text(-0.09, 4.73 - i, s, va="center", ha="right", weight="bold")
    items = []
    for i, flags in enumerate(PRESENCE):
        values = mapping[flags]
        scores = detection_metrics(*values)
        items.append({"tp": values[0], "fp": values[1], "fn": values[2], **scores})
        ax.add_patch(
            Rectangle(
                (i, 0.13), 1, 5.08, fc=lighten(look.spec["ink"], 0.88 + 0.07 * (i % 2)), ec="none"
            )
        )
        for j in (0, 1):
            y = 4.73 - j
            ax.add_patch(
                Rectangle(
                    (i + 0.11, y - 0.39), 0.78, 0.78, fc="white", ec=look.spec["muted"], lw=0.7
                )
            )
            for edge in (0.25, 0.5, 0.75):
                z = 0.78 * edge
                ax.plot([i + 0.11 + z] * 2, [y - 0.39, y + 0.39], color="#BAC0C1", lw=0.45)
                ax.plot([i + 0.11, i + 0.89], [y - 0.39 + z] * 2, color="#BAC0C1", lw=0.45)
            c = look.color(j)
            indices = [0, 2] if not j else [0, 1]
            for k in indices:
                if flags[k]:
                    offset = {0: (0.11, 0.0), 1: (0.5, -0.39), 2: (0.5, 0.0)}[k]
                    x0, y0 = i + offset[0], y + offset[1]
                    ax.add_patch(Rectangle((x0, y0), 0.39, 0.39, fc=c, ec="none", zorder=3))
                    ax.text(
                        x0 + 0.195,
                        y0 + 0.195,
                        ["TP", "FP", "FN"][k],
                        color=cell_text(to_rgb(c)),
                        va="center",
                        ha="center",
                        fontsize="x-small",
                        weight="bold",
                        zorder=4,
                    )
        for j, v in enumerate(scores.values()):
            value = "NA\n(0/0)" if v is None else str(int(v)) if v in [0, 1] else f"{v:.3f}"
            ax.text(
                i + 0.5,
                2.71 - j,
                value,
                ha="center",
                va="center",
                color=look.color(2) if v is None else look.spec["ink"],
                weight="bold" if v is None else "normal",
            )
    return (
        fig,
        (
            "列表示匹配后 TP、FP、FN 是否出现；图块只编码有无，数值按实际计数计算。"
            "NA 是分母为零，不当作零分或满分。F1 直接由三项计数计算。"
        ),
        {"cases": items},
    )


def tie_integrals(scores: np.ndarray, hit: np.ndarray, n_reference: int) -> dict:
    """Audit the two grouping and two area conventions for a fixed match list.

    Within equal scores the caller controls the original ordering. The trapezoids
    start at recall zero with the first observed precision. No area is appended
    after the last reachable recall. This is not a dataset-specific evaluator.
    """
    require(
        scores.ndim == 1 and scores.shape == hit.shape and len(hit) > 0,
        "Expected a scored list with one hit indicator per prediction",
    )
    require(
        np.isfinite(scores).all() and np.logical_and(scores >= 0, scores <= 1).all(),
        "Scores must lie in [0, 1]",
    )
    require(
        isinstance(n_reference, (int, np.integer))
        and n_reference > 0
        and np.isin(hit, [0, 1]).all()
        and hit.sum() <= n_reference,
        "Invalid hit counts",
    )
    order = np.argsort(-scores.astype(float), kind="stable")
    total = np.cumsum(hit[order], dtype=float)
    end = np.r_[np.diff(scores[order]) != 0, True]
    results = {}
    for name, take in [("ranked", np.ones(len(scores), bool)), ("grouped", end)]:
        precision = total[take] / np.arange(1, len(hit) + 1)[take]
        recall = total[take] / n_reference
        dr = np.diff(np.r_[0.0, recall])
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        previous = np.r_[precision[0], precision[:-1]]
        results[name] = {
            "score": scores[order][take].tolist(),
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "envelope": float(dr @ envelope),
            "trapezoid": float(dr @ ((previous + precision) / 2)),
            "right_step": float(dr @ precision),
        }
    return results


def plot_ties(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Visualize the supplied reference-to-prediction matching and four integrals."""
    d = validate(frame, "role id x# y# width# height# score# match", "role id")
    require(set(d.role) == {"reference", "prediction"}, "Expected both box roles")
    require(
        (d[["x", "y"]] >= 0).all().all()
        and (d[["width", "height"]] > 0).all().all()
        and (d.x + d.width <= 1 + 1e-12).all()
        and (d.y + d.height <= 1 + 1e-12).all(),
        "Use normalized boxes within a unit square",
    )
    refbox = d[d.role == "reference"].set_index("id")
    pred = d[d.role == "prediction"]
    require(
        1 <= len(refbox) <= 12 and 2 <= len(pred) <= 9,
        "Use at most 12 references and 2-9 predictions",
    )
    require(
        "-" not in refbox.index and refbox.score.eq(0).all() and refbox.match.eq("-").all(),
        "References need a distinct ID, score 0 and match '-'",
    )
    unit(pred.score)
    require(
        pred.score.nunique() < len(pred) and pred.score.nunique() >= 2,
        "Supply scored predictions with a tie and at least two distinct values",
    )
    links = pred.loc[pred.match != "-", "match"]
    require(links.is_unique and set(links) <= set(refbox.index), "Need one-to-one reference IDs")
    for row in pred[pred.match != "-"].itertuples():
        gt = refbox.loc[row.match]
        require(
            max(row.x, gt.x) < min(row.x + row.width, gt.x + gt.width)
            and max(row.y, gt.y) < min(row.y + row.height, gt.y + gt.height),
            "A declared match has no intersection",
        )
    hits = pred.match.ne("-").to_numpy()
    result = tie_integrals(pred.score.to_numpy(float), hits, len(refbox))
    fig, (ax, key) = plt.subplots(
        1, 2, figsize=(8.45, 3.54), gridspec_kw={"width_ratios": [1, 1.28]}, layout="constrained"
    )
    ax.set(aspect="equal", xlim=(0, 1), ylim=(1, 0))
    ax.set_axis_off()
    for v in np.arange(0, 1.001, 0.05):
        ax.plot([v, v], [0, 1], color="#B1B9BB", lw=0.36)
        ax.plot([0, 1], [v, v], color="#B1B9BB", lw=0.36)
    for i, group in enumerate([refbox, pred]):
        for r in group.itertuples():
            ax.add_patch(
                Rectangle(
                    (r.x, r.y),
                    r.width,
                    r.height,
                    fill=False,
                    edgecolor=look.color(i),
                    lw=look.spec["line_width"],
                    linestyle="--" if i and look.spec["palette"] == "mono" else "-",
                    zorder=3,
                )
            )
            if i:
                ax.text(
                    r.x + r.width / 2,
                    r.y + r.height / 2,
                    ("TP" if r.match != "-" else "FP") + f"\n{r.score:.2f}",
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    zorder=4,
                    bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.42),
                )
    handles = [
        Rectangle(
            (0, 0),
            1,
            1,
            fc="none",
            ec=look.color(i),
            lw=1.6,
            linestyle="--" if i and look.spec["palette"] == "mono" else "-",
        )
        for i in range(2)
    ]
    ax.legend(
        handles,
        ["Reference", "Prediction"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        fontsize="small",
    )
    key.set(xlim=(0, 2), ylim=(0, 2))
    key.set_axis_off()
    for j, (opt, label) in enumerate([("envelope", "Envelope"), ("trapezoid", "Trapezoids")]):
        for i, (name, step) in enumerate(
            [("ranked", "One per prediction"), ("grouped", "Tied scores together")]
        ):
            key.text(
                j + 0.5,
                1.5 - i,
                step + "\n" + label + f"\nAP = {result[name][opt]:.2f}",
                ha="center",
                va="center",
                linespacing=1.68,
            )
    key.text(
        1,
        1,
        "≠"
        if len({round(v[x], 2) for v in result.values() for x in ("envelope", "trapezoid")}) > 1
        else "=",
        ha="center",
        va="center",
        fontsize="x-large",
    )
    return (
        fig,
        (
            "固定同一套预先匹配的框。上行按置信度降序、同分保持输入顺序；下行合并同分。"
            "左列积精度上包络，右列用原始节点作梯形积分。另存右端阶梯积分。"
            "这四个数用于比较实现约定，不是完整 COCO 或 Cityscapes 评价器的输出。"
        ),
        result,
    )


def plot_ordinal(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Contrast exact-match accuracy with externally declared misclassification costs."""
    d = validate(frame, "id truth# first# second# cost_first# cost_second#", "id")
    require(
        3 <= len(d) <= 12 and set(d.truth) == {0, 1, 2},
        "Need 3-12 subjects across all three grades",
    )
    costs = {}
    results = {}
    for col in ["first", "second"]:
        cost = d["cost_" + col]
        require(d[col].isin([0, 1, 2]).all() and (cost >= 0).all(), "Bad grade or cost")
        require(
            cost.loc[d.truth == d[col]].eq(0).all(), "A correct classification must have zero cost"
        )
        for y, h, c in zip(d.truth, d[col], cost):
            pair = int(y), int(h)
            require(
                pair not in costs or costs[pair] == c,
                "Inconsistent costs across the same confusion",
            )
            costs[pair] = float(c)
        results[col] = {
            "accuracy": float((d.truth == d[col]).mean()),
            "expected_cost": fsum(cost) / len(d),
        }
    fig, axes = panels(1, 1, (6.15, 1.72 + 0.45 * len(d)), look)
    ax = axes[0]
    ax.set(xlim=(-2.11, 3.18), ylim=(-1.98, len(d) + 0.48))
    ax.set_axis_off()
    for i, (col, label) in enumerate(
        zip(["truth", "first", "second"], ["Reference", "Prediction 1", "Prediction 2"])
    ):
        ax.text(i + 0.48, len(d), label, ha="center", va="center", weight="bold")
        for j, v in enumerate(d[col]):
            ax.text(
                i + 0.48,
                len(d) - j - 1,
                f"Class {int(v)}",
                ha="center",
                va="center",
                color=look.color(int(v)),
            )
        if i:
            r = results[col]
            ax.text(
                i + 0.48,
                -1.32,
                f"Accuracy = {r['accuracy']:.2f}\nEC = {r['expected_cost']:.2f}",
                ha="center",
                va="center",
                linespacing=1.5,
                fontsize="small",
            )
    for j in range(len(d)):
        ax.text(-0.26, len(d) - j - 1, f"Case {j + 1}", ha="center", va="center")
    mid = (len(d) - 1) / 2
    ax.text(-1.38, mid + 0.64, "Ordinal classes", ha="center", va="center", fontsize="small")
    ax.plot([-1.84, -0.92], [mid] * 2, color=look.spec["ink"], lw=0.85)
    for v in range(3):
        x = -1.84 + 0.46 * v
        ax.plot([x, x], [mid - 0.14, mid + 0.14], color=look.color(v), lw=1.7)
        ax.text(x, mid - 0.42, str(v), ha="center", va="center", color=look.color(v))
    return (
        fig,
        (
            "三档有序类别。EC 是按给定代价逐例算术平均，正确分类代价为零。"
            "不从标签差自动确定误判损失，须先说明代价单位和依据。"
        ),
        results,
    )
