"""Paired rank inference and triangular SMOTE parameter sweeps for Kachan et al."""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t

from .comparison import holm_adjust
from .data import grid, require, unit, validate
from .panels import constant, integers, panels, stroke
from .style import Look

METHODS = (
    "Imbalanced Random Global SMOTE Border. Safelevel ADASYN MWMOTE DBSMOTE LVQ "
    "Simplicial S-Border. S-Safelevel S-ADASYN"
).split()
# Each tuple is (line level, left rank-order index, right rank-order index).
# These are literal layout observations, NOT an inferred significance threshold.
PRINTED = {
    ("KNN", "F1"): [
        (0, 0, 2),
        (0, 3, 8),
        (0, 11, 13),
        (1, 1, 4),
        (1, 5, 12),
        (2, 2, 7),
        (3, 4, 10),
    ],
    ("GB", "F1"): [(0, 0, 4), (0, 7, 12), (1, 1, 8), (2, 3, 10)],
    ("KNN", "MCC"): [(0, 0, 3), (0, 4, 10), (1, 1, 6), (1, 7, 12), (2, 3, 7), (2, 8, 13)],
    ("GB", "MCC"): [(0, 0, 8), (0, 10, 13), (1, 1, 9), (2, 2, 11), (3, 3, 12)],
}


RANK_DIGEST = {
    ("KNN", "F1"): "5868823550de19111d06ec394d8b75edbdc63b97a53db878a192b24f76b7e240",
    ("GB", "F1"): "dda5141a8683d114c0893fb0fb0f4206a8a2aa9024a748cf071a57a2874aedbd",
    ("KNN", "MCC"): "37dac80b5c2c3b184e4b626fafb623c0ef357e0f2b14a453f0ee8f087807c6d4",
    ("GB", "MCC"): "49205c386f295fcec63918e111d33b922a7b0d4b730499eb32bf730d93e29a16",
}


def conover(scores: pd.DataFrame) -> dict:
    """Compute two-sided blocked Conover contrasts and Holm over all pairs.

    Use within-dataset midranks. The residual mean square is that of the rank
    matrix after subtracting method means; within-block means are all identical.
    """
    n, k = scores.shape
    require(n >= 3 and 3 <= k <= 20, "Use at least 3 paired datasets and 3–20 methods")
    require(np.isfinite(scores.to_numpy()).all(), "Non-finite or incomplete score table")
    ranks = scores.rank(axis=1, method="average", ascending=False)
    means = ranks.mean()
    df = (n - 1) * (k - 1)
    mse = np.square(ranks.to_numpy() - means.to_numpy()).sum() / df
    require(mse > 0, "No residual rank variation; Conover contrasts are undefined")
    omnibus = friedmanchisquare(*scores.to_numpy().T)
    require(np.isfinite(omnibus.pvalue), "Undefined Friedman test")
    se = np.sqrt(2 * mse / n)
    rows, cols = np.triu_indices(k, 1)
    raw = 2 * t.sf(np.abs(means.to_numpy()[rows] - means.to_numpy()[cols]) / se, df=df)
    adjusted = holm_adjust(raw)
    pairs = []
    for i, j, p, q in zip(rows, cols, raw, adjusted):
        pairs.append(
            {"first": means.index[i], "second": means.index[j], "raw": float(p), "holm": float(q)}
        )
    return {
        "n": n,
        "ranks": means.to_dict(),
        "friedman": float(omnibus.statistic),
        "omnibus_p": float(omnibus.pvalue),
        "df": df,
        "standard_error": float(se),
        "pairs": pairs,
    }


def _groups(labels: list[str], pairs: list[dict]) -> list[tuple[int, int, int]]:
    """Pack maximal contiguous non-rejected sets; check *all* pairs in a bar."""
    blocked = {frozenset((row["first"], row["second"])) for row in pairs if row["holm"] < 0.05}
    ends = []
    groups = []
    for i in range(len(labels) - 1):
        j = i
        while j + 1 < len(labels) and all(
            frozenset((m, labels[j + 1])) not in blocked for m in labels[i : j + 1]
        ):
            j += 1
        if i == j or (groups and j <= groups[-1][2]):
            continue
        level = next((k for k, last in enumerate(ends) if last < i), len(ends))
        if level == len(ends):
            ends.append(j)
        else:
            ends[level] = j
        groups.append((level, i, j))
    return groups


def _diagram(info: dict, look: Look) -> plt.Figure:
    """Put the best rank on the left and route labels to two opposing margins."""
    pairs = sorted(info["ranks"].items(), key=lambda row: row[1])
    levels = 1 + max((s[0] for s in info["bars"]), default=-1)
    left, right = pairs[0][1], pairs[-1][1]
    spread = max(right - left, 1.0)
    center = (left + right) / 2
    lo, hi = center - 0.59 * spread, center + 0.59 * spread
    half = (len(pairs) + 1) // 2
    height = (0.56 + 0.167 * (levels + half)) * max(1, look.spec["font_size"] / 10)
    fig, ax = plt.subplots(figsize=(9.25, height), layout="constrained")
    ax.set_axis_off()
    ax.set(xlim=(lo - 0.235 * spread, hi + 0.235 * spread), ylim=(levels + half + 0.58, -1.03))
    ax.hlines(0, lo, hi, color=look.spec["ink"], lw=0.62)
    ticks = np.arange(max(1, int(np.ceil(lo))), min(len(pairs), int(np.floor(hi))) + 1)
    if info["metric"] == "F1" and len(ticks) > 6:
        ticks = ticks[ticks % 2 == 0]
    for v in ticks:
        ax.vlines(v, -0.17, 0, color=look.spec["ink"], lw=0.6)
        ax.text(v, -0.3, str(v), ha="center", va="bottom", fontsize="small")
    for level, i, j in info["bars"]:
        ax.hlines(
            level + 1,
            pairs[i][1],
            pairs[j][1],
            lw=look.spec["line_width"] * 1.5,
            color=look.color(0),
            zorder=3,
        )
    for i, (m, rank) in enumerate(pairs):
        lhs = i < half
        y = levels + 1 + (i if lhs else len(pairs) - 1 - i)
        x = lo if lhs else hi
        ax.plot([rank, rank, x], [0, y, y], color=look.color(1), lw=0.55, zorder=1)
        ax.text(
            x,
            y,
            f"{m} ({rank:.4g}) " if lhs else f" ({rank:.4g}) {m}",
            ha="right" if lhs else "left",
            va="center",
            color=look.spec["series"].get(m, {}).get("color", look.spec["ink"]),
        )
    return fig


def plot_conover(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use fresh comparisons except for explicit fingerprinted article ranks."""
    data = validate(frame, "dataset method metric value#", "dataset method")
    require(
        data.metric.nunique() == 1 and data.metric.iloc[0] in {"F1", "MCC"},
        "Use one metric: F1 or MCC",
    )
    metric = data.metric.iloc[0]
    require(
        metric == ("F1" if kind == "simple_fone" else "MCC"), "Incorrect metric for this template"
    )
    if data.dataset.str.startswith("published_rank:").any():
        return _printed(data, look)
    require(data.value.between(-1 if metric == "MCC" else 0, 1).all(), "Score outside metric range")
    info = conover(grid(data, "dataset", "method", "value"))
    order = sorted(info["ranks"], key=info["ranks"].get)
    info["metric"] = metric
    info["bars"] = _groups(order, info["pairs"]) if info["omnibus_p"] < 0.05 else []
    info["alpha"] = 0.05
    info["adjustment"] = "Holm per classifier and metric, all method pairs"
    note = (
        f"按数据集对 {metric} 降序取中秩，平均秩越小越好。"
        "Friedman 总体检验通过后，粗线表示组内任意两方法均未通过双侧 Conover 检验"
        "（本图全部方法对作 Holm 校正，阈值 0.05），不能据此断言等效。"
    )
    if info["omnibus_p"] >= 0.05:
        note = f"按数据集对 {metric} 降序取中秩，平均秩越小越好。Friedman 总体检验未达到 0.05，不画事后比较横线。"
    return _diagram(info, look), note, info


def _printed(d: pd.DataFrame, look: Look) -> tuple:
    """Never transfer original bar positions to custom scores."""
    require(d.dataset.nunique() == 1, "Separate printed ranks from scores")
    key = (d.dataset.iloc[0].partition(":")[2], d.metric.iloc[0])
    require(
        key in PRINTED and set(d.method) == set(METHODS),
        "Expected one published Simplicial SMOTE panel",
    )
    values = d.set_index("method").loc[METHODS, "value"]
    signature = ",".join(f"{v:.4f}" for v in values).encode()
    require(
        hashlib.sha256(signature).hexdigest() == RANK_DIGEST[key]
        and values.eq(values.round(4)).all(),
        "Published ranks differ; use raw dataset scores to recompute",
    )
    info = {
        "ranks": values.to_dict(),
        "bars": PRINTED[key],
        "classifier": key[0],
        "metric": key[1],
        "mode": "reported_geometry_only",
        "n": 21,
    }
    return (
        _diagram(info, look),
        (
            f"按 Kachan 等文中 {key[0]} 的 {key[1]} 平均秩和原图粗线位置绘制。"
            "原线与附录印刷 p 值按 0.05 分组不完全一致；仅用于对照原图，不是重新计算的显著性结论。"
        ),
        info,
    )


def sensitivity(frame: pd.DataFrame) -> dict:
    """Require actual triangular cells for each dataset and one baseline per k."""
    d = validate(frame, "dataset k# p# f1# smote_f1#", "dataset k p")
    for c in ["k", "p"]:
        integers(d[c], 3)
    unit(d.f1)
    unit(d.smote_f1)
    constant(d, "dataset k", "smote_f1")
    require(
        d.k.isin([3, 5, 7, 9, 11]).all() and (d.p <= d.k).all(), "Only odd k=3–11 and 3 <= p <= k"
    )
    result = {}
    for ds, table in d.groupby("dataset", sort=False):
        keys = sorted(table.k.astype(int).unique())
        require(
            keys == list(range(3, int(max(keys)) + 1, 2)), "Nonconsecutive k grid within dataset"
        )
        curves = {}
        for k, block in table.groupby("k"):
            block = block.sort_values("p")
            require(block.p.tolist() == list(range(3, int(k) + 1)), "Missing feasible clique size")
            curves[str(int(k))] = {
                "p": block.p.astype(int).tolist(),
                "f1": block.f1.tolist(),
                "smote_f1": float(block.smote_f1.iloc[0]),
            }
        result[ds] = curves
    require(1 <= len(result) <= 21, "Use at most 21 tasks on a page")
    return result


def plot_sweep(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Only connect feasible clique sizes; k=3 has a single observed point."""
    info = sensitivity(frame)
    fig, axes = panels(len(info), 3, (3.25, 1.96), look)
    for j, (ax, (ds, curves)) in enumerate(zip(axes, info.items())):
        for i, (k, curve) in enumerate(curves.items()):
            label = "k=" + k
            sty = stroke(look, i, label, marker="_" if k == "3" else "")
            if look.spec["palette"] == "mono":
                sty.update(marker=("o", "s", "^", "D", "v")[i], linestyle="-")
            ax.axhline(curve["smote_f1"], color=sty["color"], ls="--", lw=0.82, alpha=0.9)
            ax.plot(curve["p"], curve["f1"], label=label, **sty)
        last = max(map(int, curves))
        ax.set_xticks(range(3, last + 1))
        ax.set_xlim(2.6, last + 0.4)
        ax.set_ylabel("F1 score", fontsize="small")
        ax.set_xlabel(f"p\n({chr(97 + j)})  {ds}", fontsize="small")
        ax.tick_params(length=2, labelsize="x-small", pad=1.5)
        ax.locator_params(axis="y", nbins=4)
        ax.legend(
            loc="best",
            fontsize="xx-small",
            frameon=True,
            framealpha=0.85,
            ncol=1,
            handlelength=1.7,
            labelspacing=0.16,
            handletextpad=0.38,
            borderpad=0.27,
        )
    return (
        fig,
        (
            "每个面板为一个数据集。各颜色区分邻居数 k，同色虚线为相同 k 的 SMOTE；"
            "实测点只连接团大小 p 从 3 到 k 的合法组合。k=3 仅有一个点。只使用训练折内部的验证结果选参。"
        ),
        info,
    )


def plot_shapes(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Inspect four explicit simulated classification geometries."""
    data = validate(frame, "shape id role x# y#", "shape id")
    names = ["moons", "swiss_roll", "gaussian_ring", "rings"]
    require(set(data["shape"]) == set(names), "Missing synthetic geometry")
    fig, axes = panels(4, 4, (2.47, 2.32), look)
    stats = {}
    for j, (ax, name) in enumerate(zip(axes, names)):
        block = data.loc[data["shape"] == name]
        counts = block.role.value_counts().to_dict()
        require(
            set(counts) == {"minority", "majority"} and counts["majority"] > counts["minority"],
            "Each panel must contain original majority and minority classes",
        )
        for i, role in enumerate(["majority", "minority"]):
            p = block.loc[block.role == role]
            spec = look.spec["roles"].get(role, {})
            marker = spec.get("marker", "^" if i and look.spec["palette"] == "mono" else "o")
            ax.scatter(
                p.x,
                p.y,
                s=look.spec["marker_size"] ** 2 * 0.54,
                c=spec.get("color", look.color(i)),
                marker=marker,
                linewidths=0.4,
            )
        ax.tick_params(length=2, labelsize="x-small", pad=1.4)
        ax.locator_params(nbins=5)
        ax.set_box_aspect(1)
        stats[name] = counts
    return (
        fig,
        "依次为双月、两条螺旋、环内高斯与同心环；各面板分别显示二维原始坐标，点色按当前类别配色映射，类别数量见审计记录。",
        stats,
    )
