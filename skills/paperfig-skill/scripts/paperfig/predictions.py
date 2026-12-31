"""Paired binary predictions and calibration diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .data import grid, require, unit, validate
from .layout import legend, panel, panels
from .style import Look, cell_text


def plot_predictions(frame: pd.DataFrame, kind: str, _: str, look: Look) -> tuple:
    """Check sample alignment and compute binary curves, counts or calibration."""
    point_scale = (look.spec["marker_size"] / 4) ** 2
    d = validate(
        frame, "method id truth# " + ("pred#" if kind == "confusion" else "score#"), "method id"
    )
    truth = grid(d, "id", "method", "truth")
    require((truth.nunique(axis=1) == 1).all(), "Conflicting truth for the same id")
    require(set(d.truth) == {0, 1}, "Require both 0 and 1, with 1 as event")
    methods = d.method.unique()
    require(len(methods) <= 8, "Use up to 8 methods")
    if kind == "confusion":
        require(set(d.pred) <= {0, 1}, "Binary predictions required")
        fig, axes = panels(len(methods), h=2.3)
    else:
        fig, ax = plt.subplots(figsize=(4.1, 3.35), layout="constrained")
        if kind == "calibration":
            unit(d.score)
    info = {}
    strokes = look.series(methods)
    cmap = look.heatmap()
    for j, name in enumerate(methods):
        sub = d[d.method == name]
        y = sub.truth
        c = strokes[name]["color"]
        if kind == "confusion":
            ax = axes[j]
            panel(ax, j, name)
            counts = confusion_matrix(y, sub.pred, labels=[0, 1])
            ratios = counts / counts.sum(axis=1, keepdims=True)
            ax.imshow(ratios, vmin=0, vmax=1, cmap=cmap)
            for (a, b), val in np.ndenumerate(ratios):
                ax.text(
                    b,
                    a,
                    f"{counts[a, b]}\n{val:.1%}",
                    va="center",
                    ha="center",
                    color=cell_text(cmap(val)),
                )
            ax.set_xticks([0, 1], ["0", "1"])
            ax.set_yticks([0, 1], ["0", "1"])
            ax.set(xlabel="Predicted", ylabel="Observed")
            info[name] = counts.tolist()
        elif kind == "pr":
            prec, rec, _thr = precision_recall_curve(y, sub.score)
            ap = average_precision_score(y, sub.score)
            ax.step(
                rec,
                prec,
                where="post",
                label=f"{name}  AP {ap:.3f}",
                color=c,
                ls=strokes[name]["linestyle"],
            )
            info[name] = {"AP": float(ap)}
        elif kind == "roc":
            fpr, tpr, _thr = roc_curve(y, sub.score)
            auc = roc_auc_score(y, sub.score)
            ax.plot(
                fpr, tpr, label=f"{name}  AUC {auc:.3f}", color=c, ls=strokes[name]["linestyle"]
            )
            info[name] = {"ROC-AUC": float(auc)}
        else:
            bins = np.minimum((10 * sub.score).astype(int), 9)
            agg = sub.groupby(bins).agg(
                x=("score", "mean"), rate=("truth", "mean"), count=("id", "size")
            )
            ax.scatter(
                agg.x,
                agg.rate,
                s=(8 + 125 * agg["count"] / len(sub)) * point_scale,
                color=c,
                marker=strokes[name]["marker"],
                alpha=0.83,
                label=name,
            )
            info[name] = agg.to_dict("records")
    if kind != "confusion":
        if kind == "pr":
            ax.axhline(
                d.truth.mean(),
                color=look.spec["muted"],
                ls=":",
                label=f"Prevalence {d.truth.mean():.3f}",
            )
            ax.set(xlabel="Recall", ylabel="Precision")
        else:
            ax.plot(
                [0, 1], [0, 1], ":", color=look.spec["muted"], lw=look.spec["line_width"] * 0.75
            )
            ax.set(
                xlabel="False positive rate" if kind == "roc" else "Mean predicted probability",
                ylabel="True positive rate" if kind == "roc" else "Observed positive fraction",
            )
        ax.set(xlim=(-0.015, 1.015), ylim=(-0.015, 1.015))
        ax.grid(look.spec["grid"])
        legend(fig, look, *ax.get_legend_handles_labels(), ncols=2)
    notes = {
        "pr": "阶梯曲线对应平均精度 AP，水平虚线为正类比例。AP 采用召回增量加权。",
        "roc": "曲线以正类得分排序，虚线为随机排序参照，面积为 ROC-AUC。",
        "confusion": "行表示真实类别，列表示预测类别。标注为样本数与行内百分比。",
        "calibration": "正类预测概率按 10 个等宽区间分箱，省略空箱，点大小随箱内占比增大，虚线表示理想校准。",
    }
    return (
        fig,
        (
            f"共 {len(truth)} 个配对样本，其中正类（1）共 {int(truth.iloc[:, 0].sum())} 个。"
            + notes[kind]
        ),
        info,
    )
