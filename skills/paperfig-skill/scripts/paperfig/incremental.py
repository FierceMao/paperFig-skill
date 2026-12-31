"""Learning with missing negative labels and with sequentially arriving classes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

CIL_SCENARIOS = ("Conventional", "Ordered", "Shuffled")


def pu_risks(frame: pd.DataFrame) -> pd.DataFrame:
    """Evaluate PN, unbiased PU and non-negative PU on their own trained models."""
    d = validate(
        frame.reset_index(drop=True),
        "model learner epoch# prior# pos_pos# test_pos# test_neg#",
        "model learner epoch",
    )
    integers(d.epoch)
    require(set(d.model) == {"Linear", "MLP"}, "Supply the linear and MLP experiments")
    require(d.prior.nunique() == 1 and 0 < d.prior.iloc[0] < 1, "Fix a training prior in (0,1)")
    for col in ("pos_pos", "test_pos", "test_neg"):
        unit(d[col])
    # PN has no unlabeled pool. PU has no observed negative training examples.
    for col in ("neg_neg", "pos_neg", "unl_neg"):
        mask = d.learner.eq("PN") if col == "neg_neg" else d.learner.ne("PN")
        require(col in d, f"Missing conditional training loss {col}")
        values = pd.to_numeric(d.loc[mask, col], errors="raise")
        unit(values)
        d[col] = values.reindex(d.index)
    require(d.epoch.nunique() >= 2, "Need multiple epochs")
    for model, data in d.groupby("model"):
        expected = {"PN", "uPU"} if model == "Linear" else {"PN", "uPU", "nnPU"}
        require(set(data.learner) == expected, f"Unexpected {model} learner set")
        complete(data, "learner epoch")
    d["test"] = d.prior * d.test_pos + (1 - d.prior) * d.test_neg
    correction = d.unl_neg - d.prior * d.pos_neg
    contribution = np.where(
        d.learner == "PN",
        (1 - d.prior) * d.neg_neg,
        np.where(d.learner == "nnPU", np.maximum(0, correction), correction),
    )
    d["train"] = d.prior * d.pos_pos + contribution
    return d


def plot_pu(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot risks, keeping negative estimates and the supervised evaluation separate."""
    d = pu_risks(frame)
    fig, axes = panels(2, 2, (3.85, 3.12), look)
    info = {"prior": float(d.prior.iloc[0]), "models": {}}
    for j, (model, subtitle) in enumerate(
        [("Linear", "(a) Plain linear model"), ("MLP", "(b) Multilayer perceptron (MLP)")]
    ):
        ax = axes[j]
        if look.source_colors(kind):
            ax.set_facecolor("#e5e5e5")
            if look.spec["grid"]:
                ax.grid(True, color="white", lw=0.6)
            for border in ax.spines.values():
                border.set_visible(False)
        info["models"][model] = {}
        for i, learner in enumerate(("PN", "uPU", "nnPU")):
            sub = d[(d.model == model) & (d.learner == learner)].sort_values("epoch")
            if sub.empty:
                continue
            info["models"][model][learner] = sub[["epoch", "train", "test"]].to_dict("records")
            for key, line in (("test", "-"), ("train", "--")):
                style = stroke(look, i, learner, marker="")
                style["linestyle"] = line
                if look.spec["palette"] == "mono":
                    style["marker"] = ("o", "s", "^")[i]
                    style["markevery"] = max(1, len(sub) // 8)
                ax.plot(sub.epoch, sub[key], label=f"{learner} {key}", **style)
        if not j:
            legend(ax, loc="lower left", frameon=False)
        else:
            ax.axhline(0, color=look.spec["muted"], ls="-.", lw=0.8)
            legend(ax, loc="lower left", frameon=False, fontsize="x-small")
        ax.margins(x=0.0)
        ax.set(xlabel="Epoch\n\n" + subtitle, ylabel="Risk w.r.t. surrogate loss")
    return (
        fig,
        (
            "虚线为各模型按自身训练目标计算的风险估计，实线为在有标签测试集上统一计算的 PN 风险。"
            "uPU 的负估计保留；nnPU 只截断负类风险项。线性面板沿用原图的两条方法路径。"
        ),
        info,
    )


def plot_incremental(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Average over the classes seen so far, then average equally over tasks."""
    d = validate(frame, "scenario method seen# class correct# total#", "scenario method seen class")
    integers(d.seen, 1)
    integers(d.total, 1)
    integers(d.correct)
    require((d.correct <= d.total).all(), "Correct exceeds class support")
    require(set(d.scenario) == set(CIL_SCENARIOS), "Supply Conventional, Ordered and Shuffled")
    constant(d, "scenario class", "total")
    d["accuracy"] = 100 * d.correct / d.total
    methods = [m for m in ordered(d, "method") if m != "Joint"]
    require(1 <= len(methods) <= 6, "Need one to six incremental methods")
    grid = list(range(50, 101, 5))
    fig, axes = panels(3, 3, (3.79, 3.44), look, True)
    stats = {}
    for i, name in enumerate(CIL_SCENARIOS):
        block = d[d.scenario == name]
        joint = block[block.method == "Joint"]
        inc = block[block.method != "Joint"]
        require(
            len(joint) == 100 and joint.seen.eq(100).all(),
            "Joint must cover 100 classes only at the end",
        )
        require(sorted(inc.seen.unique()) == grid, "Use 50 classes then ten increments of five")
        previous = set()
        for stage, sub in inc.groupby("seen"):
            complete(sub, "method class")
            current = set(sub["class"])
            require(
                len(current) == stage and previous <= current and set(sub.method) == set(methods),
                "Methods must cover the same nested set of seen classes",
            )
            previous = current
        require(previous == set(joint["class"]), "Joint and final class sets disagree")
        ax = axes[i]
        joint_acc = float(joint.accuracy.mean())
        stats[name] = {"joint_pct": joint_acc, "methods": {}}
        for j, m in enumerate(methods):
            acc = inc[inc.method == m].groupby("seen").accuracy.mean()
            avg = float(acc.mean())
            stats[name]["methods"][m] = {"accuracy_pct": acc.tolist(), "incremental_mean_pct": avg}
            ax.plot(
                grid,
                acc,
                **stroke(look, j, m, marker="o"),
                lw=0.98,
                ms=3.2,
                label=f"{m}({avg:.2f})",
            )
        ax.plot([100], [joint_acc], marker="*", color=look.spec["ink"], ms=5)
        ax.annotate(
            f"joint({joint_acc:.2f})",
            (100, joint_acc),
            xytext=(-1, 5),
            textcoords="offset points",
            ha="right",
            fontsize="x-small",
        )
        ax.margins(x=0.028, y=0.19)
        ax.set_xticks(grid)
        ax.tick_params(labelsize="small")
        label = "Conventional CIL" if i == 0 else name + " LT-CIL"
        ax.set(xlabel=f"Number of classes\n\n({chr(97 + i)}) {label}", ylabel="Accuracy (%)")
        legend(
            ax,
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            ncol=2,
            frameon=False,
            fontsize="x-small",
        )
    return (
        fig,
        (
            "常规、有序长尾与随机顺序长尾的类增量任务。每次按当前全部已见类别宏平均测试准确率，"
            "图例括号内为含初始任务在内的 11 个阶段等权平均。星号是只在终点报告的联合训练结果。"
        ),
        stats,
    )
