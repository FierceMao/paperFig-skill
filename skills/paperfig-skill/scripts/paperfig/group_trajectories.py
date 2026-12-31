"""Per-group training and validation accuracy under two controlled designs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .data import require, validate
from .panels import complete, constant, integers, ordered, panels
from .style import Look, lighten

REGULARIZATION = ("ERM-default", "DRO-default", "ERM-strong", "DRO-strong")
ADJUSTMENTS = ("0", "1", "2", "4")


def plot_group_paths(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep all four group traces visible rather than selecting a worst-group identity."""
    adjustment = kind == "group_adjustment"
    designs = ADJUSTMENTS if adjustment else REGULARIZATION
    d = validate(frame, "setting group partition step# correct# support#")
    complete(d, "setting group partition step")
    integers(d.correct)
    integers(d.support, 1)
    require(d.correct.le(d.support).all(), "Group hits exceed support")
    require(set(d.setting) == set(designs), f"Expected settings {designs}")
    require(set(d.partition) == {"train", "validation"}, "Only aligned train and validation series")
    groups = ordered(d, "group")
    require(len(groups) == 4, "Use the four target-by-attribute groups")
    steps = np.sort(d.step.unique())
    require(len(steps) >= 2 and steps[0] >= 0, "Need two or more nonnegative times")
    constant(d, "group partition", "support")
    titles = (
        ["C = " + k for k in designs]
        if adjustment
        else [
            k.split("-")[0]
            + ("\nStandard Regularization" if "default" in k else "\nStrong L2 Penalty")
            for k in designs
        ]
    )
    fig, axes = panels(4, 4, (2.82, 2.02), look)
    stats = {"group_order": groups, "steps": steps.tolist(), "accuracy": {}}
    d["accuracy"] = d.correct / d.support
    low = min(0.70, np.floor(d.accuracy.min() * 10) / 10) if adjustment else 0
    handles = []
    for ax, setting, title in zip(axes, designs, titles):
        record = {}
        for partition in ("train", "validation"):
            block = d[(d.setting == setting) & (d.partition == partition)]
            table = block.pivot(index="step", columns="group", values="accuracy").loc[steps, groups]
            record[partition] = {
                "groups": table.to_dict(orient="list"),
                "worst": table.min(axis=1).tolist(),
            }
            for j, name in enumerate(groups):
                color = look.spec["series"].get(name, {}).get("color", look.color(j))
                line = ["-", "--", ":", "-."][j] if look.spec["palette"] == "mono" else "-"
                ax.plot(
                    steps,
                    table[name],
                    lw=1.15 if partition == "validation" else 0.89,
                    color=lighten(color, 0.51) if partition == "train" else color,
                    linestyle=line,
                )
                if partition == "validation" and ax == axes[0]:
                    handles.append(Line2D([], [], color=color, lw=1.3, label=name, linestyle=line))
        stats["accuracy"][setting] = record
        ax.set(xlim=(steps[0], steps[-1]), ylim=(low, 1.009), xticks=[], xlabel="Training Time")
        ax.set_yticks([low, 1])
        ax.set_title(title, pad=4)
        if ax == axes[0]:
            ax.set_ylabel("Accuracy")
        else:
            ax.tick_params(labelleft=False)
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=4,
        frameon=True,
        fancybox=False,
        fontsize="small",
        borderpad=0.28,
    )
    message = (
        "从左到右依次为组调整系数 0、1、2、4。"
        if adjustment
        else "从左到右依次为常规正则化下的 ERM、DRO 及较强 L2 惩罚下的 ERM、DRO。"
    )
    return (
        fig,
        (
            message
            + "颜色或线型区分目标标签与属性组成的四个子群，浅线为训练准确率，深线为验证准确率。"
            "各组以本组的样本量为分母，浅线不表示不确定性。"
        ),
        stats,
    )
