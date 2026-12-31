"""Vision experiments: gradients, pixel-level scores and open-world recognition."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

STEPS = [5000, 10000, 20000, 30000, 40000, 50000, 60000, 70000]


def plot_gradients(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Accumulate absolute *weighted* logit-gradient totals through each checkpoint."""
    d = validate(frame, "method step# class train_n# pos_abs# neg_abs#")
    complete(d, "method step class")
    constant(d, "class", "train_n")
    integers(d.train_n, 1)
    require(
        (d[["pos_abs", "neg_abs"]] >= 0).all().all(), "Require nonnegative absolute gradient sums"
    )
    methods = ordered(d, "method")
    require(
        len(methods) == 2 and sorted(d.step.unique()) == STEPS,
        "Need two methods and the eight EQL v2 checkpoints",
    )
    order = (
        d.drop_duplicates("class")
        .sort_values("train_n", ascending=False, kind="stable")["class"]
        .tolist()
    )
    require(len(order) >= 2, "Need at least two categories")
    data = d.sort_values("step").copy()
    cumulative = data.groupby(["method", "class"])[["pos_abs", "neg_abs"]].cumsum()
    require((cumulative.neg_abs > 0).all(), "Zero cumulative negative gradient: ratio undefined")
    data["ratio"] = cumulative.pos_abs / cumulative.neg_abs
    fig, axes = panels(len(STEPS), 4, (2.67, 2.01), look)
    window = max(1, int(round(len(order) / 50)))
    stats = {"class_order": order, "display_window": window, "ratios": {}}
    for ax, t in zip(axes, STEPS):
        part = data[data.step == t]
        stats["ratios"][str(t)] = {}
        for i, m in enumerate(methods):
            series = part[part.method == m].set_index("class").loc[order, "ratio"]
            stats["ratios"][str(t)][m] = series.tolist()
            style = stroke(look, i, m, marker="")
            ax.plot(series.to_numpy(), color=style["color"], alpha=0.22, lw=0.55)
            ax.plot(
                series.rolling(window, center=True, min_periods=1).mean().to_numpy(),
                label=m,
                **style,
                lw=look.spec["line_width"] * 0.84,
            )
        ax.set_title(f"iter@{t // 1000}k", pad=3)
        ax.set_ylim(0, max(1.12, data.ratio.max() * 1.045))
        ax.tick_params(labelsize="x-small", length=2, pad=1)
        ax.margins(x=0.01)
        legend(ax, loc="upper right", fontsize="x-small")
    return (
        fig,
        (
            "各训练阶段正、负样本对类别 logit 的加权梯度绝对量先各自累计后相除。"
            f"横轴按训练频数降序；浅线逐类，深线为 {window} 类居中滑动均值（显示约定）。"
        ),
        stats,
    )


def plot_segmentation(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot training/validation mIoU and objective values with separate extrema."""
    cols = ("train_miou", "val_miou", "train_loss", "val_loss")
    d = validate(frame, "method epoch# " + " ".join(key + "#" for key in cols))
    complete(d, "method epoch")
    integers(d.epoch)
    for key in cols[:2]:
        unit(d[key])
    require((d[["train_loss", "val_loss"]] >= 0).all().all(), "Expected nonnegative losses")
    require(d.epoch.nunique() >= 2, "Provide multiple epochs")
    methods = ordered(d, "method")
    require(len(methods) <= 26, "Use up to 26 methods")
    fig, axes = panels(len(methods), 3, (3.27, 2.64), look)
    stats = {}
    for j, (ax, m) in enumerate(zip(axes, methods)):
        sub = d[d.method == m].sort_values("epoch")
        stats[m] = {}
        for i, (key, name) in enumerate(
            zip(cols, ["mIoU (train)", "mIoU (val)", "Loss (train)", "Loss (val)"])
        ):
            op = "max" if i < 2 else "min"
            idx = sub[key].idxmax() if i < 2 else sub[key].idxmin()
            v = float(sub.at[idx, key])
            stats[m][key] = {op: v, "epoch": int(sub.at[idx, "epoch"])}
            ax.plot(
                sub.epoch,
                sub[key],
                **stroke(look, i, key, marker=""),
                label=f"{name}, {op}:{v:.3f}",
                lw=look.spec["line_width"] * 0.72,
            )
        ax.set_xlabel(f"({chr(97 + j)}) {m}")
        ax.tick_params(labelsize="small")
        legend(ax, loc="best", fontsize="x-small")
    return (
        fig,
        (
            "各分割损失下的训练与验证 mIoU、损失随 epoch 的变化，图例为各曲线独立极值。"
            "不同损失的绝对量不可横向比较；mIoU 与损失极值可以来自不同轮次。"
        ),
        stats,
    )


def plot_class_accuracy(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Show class-level accuracy and micro accuracy on two matching tasks."""
    d = validate(frame, "dataset method class correct# total#")
    complete(d, "dataset method class")
    integers(d.total, 1)
    integers(d.correct)
    constant(d, "dataset class", "total")
    require((d.correct <= d.total).all(), "Correct exceeds test support")
    datasets, methods = ordered(d, "dataset"), ordered(d, "method")
    labels = ordered(d, "class")
    require(len(datasets) == 2 and len(methods) == 3, "Use two datasets, three methods")
    fig, axes = panels(3, 3, (3.3, 2.77), look)
    stats = {}
    for j, dataset in enumerate(datasets):
        ax = axes[j]
        stats[dataset] = {}
        for i, m in enumerate(methods):
            sub = d[(d.method == m) & (d.dataset == dataset)].set_index("class").loc[labels]
            acc = 100 * sub.correct / sub.total
            total = 100 * sub.correct.sum() / sub.total.sum()
            spec = stroke(look, i, m, marker=("o", "^", "s")[i])
            ax.plot(range(len(labels)), acc, label=m, **spec)
            axes[2].bar(
                j + (i - 1) * 0.235,
                total,
                width=0.213,
                color=spec["color"],
                label=m if j == 0 else None,
            )
            stats[dataset][m] = {"class_pct": acc.to_dict(), "overall_pct": float(total)}
        ax.set_xticks(range(len(labels)), labels)
        ax.set(xlabel="Class Index", ylabel="Class Accuracy (%)", ylim=(-4, 110))
        ax.set_title(dataset)
    axes[2].set_xticks([0, 1], datasets)
    axes[2].set(ylabel="Overall Accuracy (%)", ylim=(0, 100))
    legend(axes[0], loc="lower left")
    legend(axes[2], loc="upper right")
    return (
        fig,
        (
            "前两幅为两组任务逐类正确数除以对应类测试数；右图总体准确率用所有正确数除以总测试量，"
            "不对类别率直接取平均。"
        ),
        stats,
    )


def plot_open_gain(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare open-set F1 with a fixed baseline, retaining negative deltas."""
    d = validate(frame, "class train_n# base_f1# method_f1#", "class")
    integers(d.train_n)
    unit(d.base_f1)
    unit(d.method_f1)
    d = d.sort_values("train_n", ascending=False, kind="stable")
    d["shot"] = np.select(
        [d.train_n > 100, d.train_n >= 20, d.train_n > 0],
        ["Many shot", "Med. shot", "Low shot"],
        default="Open set",
    )
    require(d.shot.nunique() == 4, "Include >100, 20–100, 1–19 and zero-shot classes")
    d["gain"] = d.method_f1 - d.base_f1
    fig, (counts,) = panels(1, 1, (8.64, 3.3), look)
    gain = counts.twinx()
    gain.spines["right"].set_visible(True)
    x = np.arange(len(d))
    handles = []
    info = {"order": d["class"].tolist(), "gain": d.gain.tolist(), "group_size": {}}
    start = 0
    for i, (name, block) in enumerate(d.groupby("shot", sort=False)):
        end = start + len(block)
        color = stroke(look, i, name)["color"]
        gain.axvspan(start - 0.5, end - 0.5, color=color, alpha=0.15, lw=0)
        gain.bar(x[start:end], block.gain, width=0.93, color=color, alpha=0.73, linewidth=0)
        gain.text(
            (start + end - 1) / 2,
            0.94,
            name,
            ha="center",
            va="top",
            transform=gain.get_xaxis_transform(),
            fontsize="small",
            rotation=90 if len(block) / len(d) < 0.085 else 0,
        )
        handles.append(Patch(fc=color, alpha=0.73, label=name))
        info["group_size"][name] = len(block)
        if i == 3:
            gain.axvline(start - 0.5, color=look.spec["muted"], ls="--", lw=0.85)
        start = end
    (line,) = counts.plot(x, d.train_n, color=look.color(4), lw=1, label="Class dist.")
    counts.set_xlim(-0.5, len(d) - 0.5)
    counts.set_ylim(0, d.train_n.max() * 1.12)
    counts.set(xlabel="Sorted Class ID w.r.t. Occurrences", ylabel="Number of Images per Class")
    gain.axhline(0, color=look.spec["muted"], lw=0.45)
    gain.set_ylabel("Absolute F1 Score Gains")
    span = max(0.03, d.gain.abs().max())
    gain.set_ylim(
        min(-0.35 * span, d.gain.min() - 0.08 * span), max(0.35 * span, d.gain.max() + 0.36 * span)
    )
    gain.legend(
        handles=handles + [line],
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize="small",
    )
    return (
        fig,
        (
            "按训练频次排序，曲线为训练样本数，柱为逐类 F1 减去基线 F1 的有符号差。"
            "虚线右边是训练未出现的开放类；其真实细类评估须另有标注。"
        ),
        info,
    )
