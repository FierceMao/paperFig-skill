"""Original designs from SMOTE, ADG, MESA and the synthetic AM-risk study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

DEGREES = [0, 100, 200, 300, 400, 500]


def plot_smote(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display held-out minority recall or pruned tree size by oversampling dose."""
    tree = kind == "smote_tree"
    cols = "nodes#" if tree else "minority_correct# minority_total#"
    d = validate(frame, "method degree# fold " + cols)
    complete(d, "method degree fold")
    require(
        sorted(d.degree.unique()) == DEGREES and d.fold.nunique() == 10,
        "Use degrees 0–500% by 100 and ten paired folds",
    )
    names = ["SMOTE", "Replicated"]
    require(set(d.method) == set(names), "Use SMOTE and Replicated")
    if tree:
        integers(d.nodes, 1)
        d["value"] = d.nodes
    else:
        integers(d.minority_correct)
        integers(d.minority_total, 1)
        constant(d, "fold", "minority_total")
        d["value"] = d.minority_correct / d.minority_total
        unit(d.value)
        d["value"] *= 100
    constant(d[d.degree == 0], "fold", "value")
    fig, (ax,) = panels(1, 1, (5.4, 3.87), look)
    stats = {"degrees_pct": DEGREES, "folds": 10, "means": {}}
    for i, name in enumerate(names):
        series = d[d.method == name].groupby("degree").value.mean().reindex(DEGREES)
        stats["means"][name] = series.tolist()
        style = stroke(look, i, name, marker="+", line=("--", "-")[i])
        ax.plot(
            DEGREES,
            series,
            label=("Synthetic data", "Replicated data")[i],
            **style,
            lw=0.86,
            ms=6.0,
            mew=0.95,
        )
    if look.spec["grid"]:
        ax.grid(True, ls=":", color=look.spec["muted"], lw=0.7)
    ax.set(
        xticks=np.arange(0, 501, 50),
        xlim=(0, 500),
        xlabel="Degree of minority over-sampling (%)",
        ylabel="Decision tree size (number of nodes)" if tree else "Minority correct (%)",
    )
    ax.tick_params(direction="in", top=True, right=True)
    legend(ax, loc="lower right", bbox_to_anchor=(0.94, 0.19))
    outcome = "剪枝后决策树的节点数" if tree else "留出折少数类的正确识别百分比"
    return (
        fig,
        (
            "比较合成过采样与有放回复制。横轴是新增样本占训练折原始少数类的百分比，0 为共同起点；"
            f"纵轴为十个配对折中{outcome}的等权均值。"
        ),
        stats,
    )


def plot_adg(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Retain original points and encode the full minority class after sampling."""
    d = validate(frame, "method id role x# y#", "method id")
    require(set(d.role) <= {"majority", "minority", "synthetic"}, "Unsupported role")
    names = ordered(d, "method")
    require(len(names) == 4 and names[0] == "Original", "First Original, then three samplers")
    original = d[d.role != "synthetic"]
    complete(original, "method id")
    for key in ("role", "x", "y"):
        constant(original, "id", key)
    require(set(original.role) == {"majority", "minority"}, "Require two original classes")
    require(
        set(d[d.role == "synthetic"].method) == set(names[1:]), "Check generated samples per panel"
    )
    fig, axes = panels(4, 2, (3.48, 2.5), look)
    stats = {}
    for j, (name, ax) in enumerate(zip(names, axes)):
        block = d[d.method == name]
        neg = block[block.role == "majority"]
        pos = block[block.role != "majority"]
        require(
            len(neg) > len(pos) if not j else len(neg) == len(pos),
            "Require an imbalanced original panel and three balanced panels",
        )
        for i, (part, role, label) in enumerate(
            [(neg, "majority", "Maj."), (pos, "minority", "Min.")]
        ):
            override = look.spec["roles"].get(role, {})
            c = override.get("color", look.color(j if i else 0))
            symbol = override.get("marker", "+" if i else "o")
            ax.scatter(
                part.x,
                part.y,
                marker=symbol,
                s=look.spec["marker_size"] ** 2 * 0.71,
                facecolor=c if i or symbol in ("+", "x") else "none",
                edgecolor=c if symbol not in ("+", "x") else None,
                lw=0.66,
                label=label,
            )
        for values, setter in ((d.x, ax.set_xlim), (d.y, ax.set_ylim)):
            pad = max(0.01, float(values.max() - values.min()) * 0.055)
            setter(float(values.min()) - pad, float(values.max()) + pad)
        ax.set(xlabel=f"1st Feature\n({chr(97 + j)}) {name}", ylabel="2nd Feature")
        ax.tick_params(top=True, right=True, direction="in", labelsize="small")
        legend(ax, loc="upper right", markerfirst=False, frameon=True, fontsize="x-small")
        stats[name] = {
            k: int((block.role == k).sum()) for k in ("majority", "minority", "synthetic")
        }
    return (
        fig,
        (
            "共用原始点与坐标范围。空心圆表示多数类，加号合并表示原始少数类和生成样本；"
            "三个处理后的面板达到类数相等。未沿用原图仅适用于指定坐标的局部圈注。"
        )
        if not look.spec["roles"]
        else "共用原始点与坐标范围；少数类符号合并原样本和生成点，各面板标记以图例为准。",
        stats,
    )


def plot_mesa(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep each ensemble's own observed training budget, including unequal endpoints."""
    d = validate(frame, "dataset ir# method instances# repeat aucprc#")
    integers(d.instances, 1)
    require(d.ir.gt(1).all(), "Use majority-to-minority training ratios above one")
    unit(d.aucprc)
    constant(d, "dataset", "ir")
    groups = list(d.groupby("dataset", sort=False))
    methods = ordered(d, "method")
    require(
        1 <= len(groups) <= 4 and 2 <= len(methods) <= 5 and d.repeat.nunique() == 10,
        "Use 1–4 datasets, 2–5 methods and ten independent runs",
    )
    fig, axes = panels(len(groups), 4, (3.32, 2.34), look)
    stats = {}
    for j, (dataset, block) in enumerate(groups):
        ax = axes[j]
        require(set(block.method) == set(methods), "Missing method in comparison")
        stats[dataset] = {}
        for i, name in enumerate(methods):
            sample = block[block.method == name]
            complete(sample, "instances repeat")
            require(
                sample.instances.nunique() >= 2 and sample.repeat.nunique() == 10,
                "Require ten runs per observed budget on each curve",
            )
            agg = sample.groupby("instances").aucprc.agg(["mean", "std"])
            x = agg.index.to_numpy()
            m, sd = agg.to_numpy().T
            sty = stroke(look, i, name, marker=("o", "v", "s", "^", "D")[i])
            ax.plot(x, m, label=name, **sty, ms=2.9, lw=1.0)
            ax.fill_between(
                x,
                np.maximum(0, m - sd),
                np.minimum(1, m + sd),
                color=sty["color"],
                alpha=look.spec["band_alpha"],
                lw=0,
            )
            stats[dataset][name] = {"instances": x.tolist(), "mean": m.tolist(), "sd": sd.tolist()}
        ax.set_title(f"{dataset} (IR={block.ir.iloc[0]:g})")
        ax.set(
            xlabel="# Training instances", ylabel="AUCPRC", xlim=(0, block.instances.max() * 1.045)
        )
        ax.tick_params(labelsize="x-small")
        legend(ax, loc="lower right", fontsize="x-small", title="Method", title_fontsize="x-small")
    return (
        fig,
        (
            "横轴为累计参与各基学习器训练的样本数，保留每种方法的实际预算与终点。"
            "按预算对十次运行等权平均 AUCPRC。原图阴影定义未明，示例约定为正负一个样本标准差，仅显示 [0,1] 内部分。"
        ),
        stats,
    )


def plot_am_risk(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare class-balanced validation error for two samplers with and without CV."""
    d = validate(frame, "dataset method tp# fn# tn# fp#")
    complete(d, "dataset method")
    for col in ("tp", "fn", "tn", "fp"):
        integers(d[col])
    d["p"], d["n"] = d.tp + d.fn, d.tn + d.fp
    require((d.p == d.n).all() and d.p.gt(0).all(), "Use the source's balanced validation set")
    constant(d, "dataset", "p")
    names = ["SMOTE", "SMOTE-CV", "KDEO", "KDEO-CV"]
    require(set(d.method) == set(names), "Need both samplers with and without CV")
    d["risk"] = 0.5 * (d.fn / d.p + d.fp / d.n)
    rows = ordered(d, "dataset")
    fig, (ax,) = panels(1, 1, (max(6, 0.91 * len(rows)), 3.65), look)
    ax.set_facecolor("#e8e8e8" if look.source_colors(kind) else "#f5f5f5")
    for border in ax.spines.values():
        border.set_visible(False)
    if look.spec["grid"]:
        ax.grid(True, color="white", lw=0.59)
    stats = {}
    for i, method in enumerate(names):
        risk = d[d.method == method].set_index("dataset").loc[rows, "risk"]
        x = np.arange(len(rows)) + (i - 1.5) * 0.118
        sty = stroke(look, i, method, marker="x" if i % 2 else "o")
        ax.vlines(x, 0, risk, color=sty["color"], lw=0.9)
        ax.plot(x, risk, marker=sty["marker"], ls="", color=sty["color"], label=method, ms=4)
        stats[method] = risk.to_dict()
    ax.set_xticks(range(len(rows)), rows, rotation=45, ha="right")
    ax.set(xlabel="Datasets", ylabel="AM Risk", ylim=(0, max(0.04, 1.13 * d.risk.max())))
    ax.tick_params(length=0)
    legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=4, frameon=False)
    return (
        fig,
        (
            "每个点来自同一均衡验证集上的 KNN 预测。两类错误率取等权平均，越低越好；"
            "圆点与叉号分别表示固定与交叉验证选定的 K。验证集的平衡处理只服务于该论文特定评价协议。"
        )
        if not look.spec["series"]
        else "在均衡验证集上用 KNN 计算两类错误率的等权均值，越低越好；CV 表示交叉验证选择 K。",
        stats,
    )
