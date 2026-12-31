"""Trial-level imbalanced PU evaluation with and without meta-learning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

PLAIN_METHODS = ("ImbalancednnPU", "nnPU", "SMOTE", "PU-AUC", "SSImbalance")
META_METHODS = ("ImbalancedSelfPU", "Self-PU")


def plot_pu_trials(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Evaluate the designated positive class before summarizing ten training draws."""
    meta = kind == "pu_meta_f1"
    schemes = META_METHODS if meta else PLAIN_METHODS
    d = validate(frame, "positive method trial epoch# tp# fp# fn# test_n#")
    complete(d, "positive method trial epoch")
    require(set(d.method) == set(schemes), f"Use {schemes}")
    require(d.trial.nunique() == 10, "Supply ten PU training draws")
    for key in ("epoch", "tp", "fp", "fn", "test_n"):
        integers(d[key])
    d["positive_n"] = d.tp + d.fn
    constant(d, "positive", "positive_n")
    constant(d, "positive", "test_n")
    require(
        ((d.positive_n > 0) & (d.positive_n < d.test_n) & (d.positive_n + d.fp <= d.test_n)).all(),
        "Both classes and consistent confusion counts required",
    )
    epochs = np.sort(d.epoch.unique())
    require(
        len(epochs) == 200 and epochs[0] in (0, 1) and (np.diff(epochs) == 1).all(),
        "Need 200 consecutive epochs starting at 0 or 1",
    )
    positives = ordered(d, "positive")
    require(len(positives) == 3, "Use three designated positive classes")
    d["f1"] = 2.0 * d.tp / (2.0 * d.tp + d.fp + d.fn)
    fig, axes = panels(3, 3, (3.46, 2.68), look, grid=True)
    stats = {"epochs": epochs.tolist(), "trials": 10, "positive": {}}
    for idx, (ax, label) in enumerate(zip(axes, positives)):
        block = d[d.positive == label]
        rec = {
            "test_n": int(block.test_n.iloc[0]),
            "positive_n": int(block.positive_n.iloc[0]),
            "f1": {},
        }
        for j, name in enumerate(schemes):
            grouped = block[block.method == name].groupby("epoch").f1
            mean = grouped.mean().reindex(epochs).to_numpy()
            sd = grouped.std(ddof=1).reindex(epochs).to_numpy()
            rec["f1"][name] = {"mean": mean.tolist(), "sd": sd.tolist()}
            style = stroke(look, j, name, marker="")
            ax.fill_between(
                epochs, mean - sd, mean + sd, alpha=look.spec["band_alpha"], color=style["color"]
            )
            ax.plot(epochs, mean, lw=0.95, label=name, **style)
        stats["positive"][label] = rec
        panel = chr(97 + idx + (3 if meta else 0))
        ax.set(xlabel=f"Epoch\n({panel}) {label}", ylabel="F1", xticks=[0, 100, 200])
        if idx == 0:
            legend(ax, loc="best", fontsize="x-small")
    prefix = "使用元学习" if meta else "不使用元学习"
    return (
        fig,
        (
            prefix + "的正例与未标注学习。每列指定一个正类，其余为负类。"
            "先在有真值的非均衡测试集上计算每次试验的正类 F1，再按轮次取 10 次随机 PU 训练集的均值和样本标准差。"
            "阴影未在零或一处裁剪，不是置信区间。"
        ),
        stats,
    )
