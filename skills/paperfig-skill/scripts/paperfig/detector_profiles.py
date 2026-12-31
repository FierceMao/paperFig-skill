"""Distinguish classifier weight norms, proposal confidence and logit gradients."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, validate
from .panels import integers, stroke
from .style import Look

FIELDS = {
    "weight_gradients": "positive_l2# negative_l2# eql_negative_l2#",
    "positive_proposals": "baseline_n# baseline_sum# eql_n# eql_sum#",
    "logit_balance": "ce_pos# ce_neg# seesaw_pos# seesaw_neg#",
}


def detector_profile(frame: pd.DataFrame, kind: str) -> dict:
    """Derive one per-class profile at a time; smoothing is never implicit."""
    extra = FIELDS[kind]
    d = validate(frame, "class train_instances# window# " + extra, "class")
    integers(d.train_instances, 1)
    integers(d.window, 1)
    width = int(d.window.iloc[0])
    require(
        d.window.nunique() == 1 and width % 2 == 1 and width <= len(d) and len(d) >= 2,
        "Use one odd smoothing width up to the class count, or 1 for raw values",
    )
    require((d[extra.replace("#", "").split()] >= 0).all().all(), "Negative magnitude or sum")
    d = d.sort_values(["train_instances", "class"], ascending=[False, True]).reset_index(drop=True)
    if kind == "weight_gradients":
        curves = {
            "Baseline positive": d.positive_l2 * 1000,
            "Baseline negative": d.negative_l2 * 1000,
            "EQL negative": d.eql_negative_l2 * 1000,
        }
    elif kind == "positive_proposals":
        curves = {}
        for key, label in (("baseline", "Baseline"), ("eql", "EQL")):
            count, total = d[key + "_n"], d[key + "_sum"]
            integers(count, 1)
            require((total <= count).all(), "Sum of proposal probabilities exceeds count")
            curves[label] = total / count
    else:
        curves = {}
        for key, label in (("ce", "Cross-Entropy Loss"), ("seesaw", "Seesaw Loss")):
            pos, neg = d[key + "_pos"], d[key + "_neg"]
            require((neg > 0).all(), "No logit ratio with zero negative gradient mass")
            curves[label] = pos / neg
    series = {}
    for label, values in curves.items():
        require(np.isfinite(values).all(), "Non-finite class statistic")
        smoothed = values.rolling(width, center=True, min_periods=1).mean()
        series[label] = {"raw": values.astype(float).tolist(), "display": smoothed.tolist()}
    return {
        "class": d["class"].tolist(),
        "train_instances": d.train_instances.tolist(),
        "window": width,
        "series": series,
    }


def plot_detector_profile(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw the EQL and Seesaw diagnostics without mixing measurement units."""
    stats = detector_profile(frame, kind)
    fig, ax = plt.subplots(figsize=(5.22, 3.02), layout="constrained")
    x = np.arange(len(stats["class"]))
    for i, (name, curve) in enumerate(stats["series"].items()):
        style = stroke(look, i, name, marker="")
        if stats["window"] > 1:
            ax.plot(x, curve["raw"], color=style["color"], alpha=0.22, lw=0.54)
        ax.plot(x, curve["display"], label=name, **style)
    ax.set_xlabel("Sorted category index")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_ylim(bottom=0)
    if kind == "weight_gradients":
        ax.set_ylabel("Gradient norm (units of 0.001)")
        note = (
            "三条线依次表示基线正、基线负及 EQL 负样本对末层分类权重贡献的平均 L2 梯度范数。"
            "输入原始范数，纵轴以 0.001 为单位。负例包括其他类和背景提议；需先取范数再求均值。"
        )
    elif kind == "positive_proposals":
        ax.set_ylabel("Average detection score")
        ax.spines[["top", "right"]].set_visible(True)
        if look.spec["grid"]:
            ax.grid(lw=0.55)
        note = (
            "对每一类，分别用两个模型正提议的真类预测概率之和除以对应正提议总数。"
            "不是类别 AP、召回率或所有候选框的平均得分。"
        )
    else:
        ax.set_ylabel("Cumulative gradient ratio (positive / negative)")
        ax.spines[["top", "right"]].set_visible(True)
        ax.set_ylim(top=max(1.05, ax.get_ylim()[1]))
        note = (
            "对每一类，全训练期分别累积正、负样本在该类别 logit 上的梯度绝对量后取正负比。"
            "不是权重范数、逐步比值平均或有符号梯度之和。"
        )
    ax.legend(loc="best", fontsize=7.6, frameon=kind != "logit_balance")
    window = stats["window"]
    policy = (
        "不平滑。"
        if window == 1
        else f"浅线为逐类原值，深线是 {window} 类居中滑动均值，两端按可见项缩窗。"
        "原文未明确平滑窗口，该参数为显示约定。"
    )
    return fig, note + "所有曲线共用相同的训练实例数降序。" + policy, stats
