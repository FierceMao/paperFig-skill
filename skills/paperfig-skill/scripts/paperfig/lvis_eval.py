"""LVIS §4.3: size of the evaluation sets and budget for training a detector."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from .data import require, validate
from .layout import log_ticks
from .panels import integers, panels, stroke
from .style import Look


def cap_summary(frame: pd.DataFrame) -> dict:
    """Keep fixed detections, a variable cap and 20 evaluation draws per condition."""
    d = validate(
        frame, "detector vary max_pos max_neg# trial# ap_pct#", "vary max_pos max_neg trial"
    )
    require(
        d.detector.nunique() == 1 and set(d.vary) == {"negative", "positive"},
        "One fixed detector and both positive/negative panels are required",
    )
    require(d.ap_pct.between(0, 100).all(), "Mask AP must be in percent [0,100]")
    integers(d.max_neg, 1)
    integers(d.trial, 1)
    result = {"detector": d.detector.iloc[0], "whiskers_iqr": 1.5, "repetitions": 20}
    for key in ("negative", "positive"):
        block = d.loc[d.vary == key].copy()
        if key == "negative":
            require(block.max_pos.eq("all").all(), "Keep all positives when varying negatives")
            block["cap"] = block.max_neg
        else:
            require(block.max_neg.eq(50).all(), "Fix the negative cap at 50 when varying positives")
            block["cap"] = pd.to_numeric(block.max_pos, errors="raise")
            integers(block.cap, 1)
        require(2 <= block.cap.nunique() <= 12, "Provide 2-12 distinct caps per panel")
        summary = []
        for cap, rows in block.groupby("cap"):
            require(
                len(rows) == 20 and set(rows.trial) == set(range(1, 21)),
                "Need 20 distinct evaluations (trial 1-20) per cap",
            )
            ap = rows.sort_values("trial").ap_pct.to_numpy(float)
            q1, med, q3 = np.percentile(ap, [25, 50, 75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            summary.append(
                {
                    "cap": int(cap),
                    "ap_pct": ap.tolist(),
                    "mean": float(ap.mean()),
                    "quartiles": [float(q1), float(med), float(q3)],
                    "outliers": ap[(ap < low) | (ap > high)].tolist(),
                }
            )
        result[key] = summary
    return result


def plot_evaluation_caps(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Boxplots with a common AP axis for the two LVIS evaluation controls."""
    stats = cap_summary(frame)
    fig, axes = panels(2, 2, (4.25, 2.62), look)
    all_ap = [v for key in ("negative", "positive") for c in stats[key] for v in c["ap_pct"]]
    low, high = min(34, min(all_ap)), max(42, max(all_ap))
    pad = 0.06 * (high - low)
    for ax, key in zip(axes, ("negative", "positive")):
        group = stats[key]
        caps = [str(row["cap"]) for row in group]
        ax.boxplot(
            [row["ap_pct"] for row in group],
            whis=1.5,
            showmeans=True,
            widths=0.65,
            meanprops={
                "marker": "s",
                "markersize": 2.8,
                "markerfacecolor": look.color(2),
                "markeredgecolor": "none",
            },
            medianprops={"color": look.color(1), "linewidth": 0.9},
            boxprops={"color": look.color(0), "linewidth": 0.72},
            whiskerprops={"color": look.color(0), "linewidth": 0.72},
            capprops={"color": look.color(0), "linewidth": 0.72},
            flierprops={"markersize": 2.4, "markeredgecolor": look.color(0)},
        )
        rotate = sum(map(len, caps)) > 36 or len(caps) > 10
        ax.set_xticks(range(1, len(caps) + 1), caps, rotation=35 if rotate else 0, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(
            ylim=(low - pad, high + pad),
            ylabel="Mask AP (%)",
            xlabel="Max negatives per class (all positives)"
            if key == "negative"
            else "Max positives per class (up to 50 negatives)",
        )
        if look.spec["grid"]:
            ax.grid(ls="--", lw=0.55)
    return (
        fig,
        (
            "同一检测器输出在不同评估子集上的掩膜 AP。左侧保留全部正图改变各类负图上限，"
            "右侧负图上限为 50、改变正图上限。每档 20 次抽样；箱为四分位距，中线为中位数，"
            "方块为均值，须至 1.5 倍四分位距内最远值，保留离群点。横轴各档等距。"
            "输入为评估器返回的整体 AP，不能对检测框置信度或单图 AP 求平均替代。"
        ),
        stats,
    )


def plot_mask_budget(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Connect measured budget points in log-image space without fitting a curve."""
    d = validate(frame, "images# ap_pct#", "images").sort_values("images")
    integers(d.images, 1)
    require(
        2 <= len(d) <= 12 and d.ap_pct.between(0, 100).all(),
        "Use 2-12 positive training budgets and a mask AP in percent",
    )
    fig, ax = plt.subplots(figsize=(4.88, 2.66), layout="constrained")
    x, y = d.images.to_numpy(int), d.ap_pct.to_numpy(float)
    ax.set_xscale("log")
    style = stroke(look, 0, "Mask AP", marker="o", line=":")
    ax.plot(x, y, **style)
    spread = float(np.log(x[-1] / x[0]))
    sparse = np.min(np.diff(np.log(x))) / spread >= 0.105
    if sparse:
        ax.set_xticks(x, labels=[str(z) for z in x], fontsize=7.9)
        ax.xaxis.set_minor_formatter(NullFormatter())
        for n, v in zip(x, y):
            ax.annotate(
                f"{v:.1f}",
                (n, v),
                xytext=(0, 5),
                textcoords="offset points",
                va="bottom",
                ha="center",
                fontsize=7.8,
            )
    else:
        log_ticks(ax.xaxis, dense=spread < 3)
    ax.spines[["top", "right"]].set_visible(False)
    if look.spec["grid"]:
        ax.grid(which="both", ls=":", lw=0.5)
    ax.set(
        xlabel="Training set size (images)",
        ylabel="Mask AP (%)",
        ylim=(-0.7, max(42, y.max() * 1.16)),
    )
    return (
        fig,
        (
            "横轴为参与训练的不同图像数（对数刻度），纵轴为同一验证协议下的掩膜 AP。"
            "虚线仅连接实测值。原文在每个训练预算下分别选择学习率日程和权重衰减，"
            "并非只缩小评估集。未提供独立重复结果，不绘制误差带。"
        ),
        {"images": x.tolist(), "ap_pct": y.tolist(), "direct_labels": bool(sparse)},
    )
