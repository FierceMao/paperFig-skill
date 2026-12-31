"""Minority types and benchmark associations from the RBU study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .data import require, unit, validate
from .panels import complete, constant, integers, ordered, panels
from .resampling import _scatter, difficulty_index
from .style import Look

TYPES = ("safe", "borderline", "rare", "outlier")
CLASSIFIERS = ("CART", "KNN", "NB", "SVM")
COMBINED = ("F-measure", "AUC", "G-mean")
METRICS = ("Precision", "Recall", *COMBINED)
BOOTSTRAPS = 1000
SEED = 173


def minority_types(same: np.ndarray) -> np.ndarray:
    """Translate the number of non-self, same-class neighbors to four named types."""
    counts = np.asarray(same)
    require(counts.ndim == 1 and np.isin(counts, range(6)).all(), "Invalid five-neighbor count")
    return np.array(["outlier", "rare", "borderline", "borderline", "safe", "safe"])[
        counts.astype(int)
    ]


def _profile(block: pd.DataFrame) -> dict:
    """Separate original 2-D neighborhoods from counts supplied before projection."""
    mask = block.role.eq("majority").to_numpy()
    require(
        len(block) >= 6 and 0 < (~mask).sum() < mask.sum(), "Need >=6 samples and a strict minority"
    )
    mode = block.space.iloc[0]
    minority = block.loc[~mask]
    if mode == "xy":
        require(
            "same5" not in block or block.same5.fillna("").astype(str).str.strip().eq("").all(),
            "For xy omit same5; for original feature counts select projected",
        )
        _, opposite = difficulty_index(block[["x", "y"]].to_numpy(float), mask)
        counts = 5 - np.asarray(opposite)
    else:
        values = validate(minority, "same5#").same5
        integers(values)
        require(
            block.loc[mask, "same5"].fillna("").astype(str).str.strip().eq("").all(),
            "Only minority rows can carry same5",
        )
        require(
            values.le(min(5, len(minority) - 1)).all() and (5 - values <= mask.sum()).all(),
            "Impossible non-self five-neighbor count",
        )
        counts = values.to_numpy(dtype=int)
    categories = minority_types(counts)
    return {
        "dataset": block.dataset.iloc[0],
        "space": mode,
        "majority": int(mask.sum()),
        "minority": len(minority),
        "same5": dict(zip(minority.id, counts.tolist())),
        "percent": {key: float(np.mean(categories == key) * 100) for key in TYPES},
    }


def plot_neighborhoods(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Place four explicit training scenarios in the paper's 2-by-2 order."""
    d = validate(frame, "panel dataset space id role x# y#", "dataset id")
    if "split" in d:
        require(d["split"].eq("train").all(), "Use original training data only")
    require(set(d.panel) == set(TYPES), "Use one panel for each of the four types")
    require(set(d.space) <= {"xy", "projected"}, "Use xy or projected")
    require(set(d.role) == {"majority", "minority"}, "Use only original training examples")
    constant(d, "panel", "dataset")
    constant(d, "dataset", "panel")
    constant(d, "dataset", "space")
    fig, axes = panels(4, 2, (2.78, 2.78), look)
    info = {}
    descriptions = []
    for ax, name in zip(axes, TYPES):
        block = d.loc[d.panel == name]
        report = _profile(block)
        info[name] = report
        xy = block[["x", "y"]].to_numpy(float)
        majority = block.role.eq("majority").to_numpy()
        _scatter(ax, xy, majority, look, 18)
        ax.set(xticks=[], yticks=[], facecolor="#F1F1F1" if look.source_colors(kind) else "white")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_box_aspect(1)
        ax.margins(0.065)
        descriptions.append(
            f"{report['dataset']}（{name} 占少数类 {report['percent'][name]:.1f}%）"
        )
    require(
        all(
            info[t]["percent"][t] == max(r["percent"][t] for r in info.values())
            and info[t]["percent"][t] > 0
            for t in TYPES
        ),
        "Each panel must illustrate a positive, highest cross-dataset share of its named type",
    )
    role_colors = [
        look.spec["roles"].get(role, {}).get("color", look.color(i))
        for i, role in enumerate(("majority", "minority"))
    ]
    return (
        fig,
        (
            "按左上、右上、左下、右下依次为" + "、".join(descriptions) + "。"
            "各训练集按少数类样本的五个非自身近邻分类，同类邻居数 4 至 5、2 至 3、1、0 "
            "分别对应安全、边界、稀少和离群。"
            + (
                "红色表示多数类，蓝色表示少数类。"
                if look.source_colors(kind) and not look.spec["roles"]
                else f"多数类、少数类的色值依次为 {role_colors[0]}、{role_colors[1]}。"
            )
            + "颜色不表示邻域类型；如使用投影，投影仅用于展示。"
            "这里按各类型在四组间的占比选例，不表示该类型必然占本组多数。"
        ),
        info,
    )


def fold_means(frame: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Match the author's four-decimal results tables before ranking or comparing."""
    d = validate(frame, "dataset classifier method fold metric value#")
    unit(d.value)
    require(
        ref in set(d.method) and 2 <= d.method.nunique() <= 24,
        "Choose a present --reference and 2–24 methods",
    )
    require(d.fold.nunique() == 10, "Supply ten outer folds (5 x 2), each with a unique fold ID")
    complete(d, "dataset classifier metric method fold")
    means = d.groupby(["dataset", "classifier", "metric", "method"], sort=False).value.mean()
    table = means.unstack("method").loc[:, ordered(d, "method")]
    return table.round(4).sort_index()


def plot_nb_outcomes(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Count strict wins, rounded ties and losses for the fixed NB experiment."""
    table = fold_means(frame, ref)
    require(
        set(table.index.get_level_values("classifier")) == {"NB"}
        and set(table.index.get_level_values("metric")) == set(COMBINED),
        "Supply NB and the three combined metrics",
    )
    names = [m for m in table if m != ref]
    short = [{"SMOTE+TL": "STL", "SMOTE+ENN": "SENN"}.get(m, m) for m in names]
    require(len(set(short)) == len(short), "Ambiguous abbreviated method names")
    fig, axes = panels(3, 1, (max(5.3, 0.49 * len(names)), 2.05), look)
    audit = {
        "reference": ref,
        "decimals": 4,
        "datasets": sorted(table.index.get_level_values("dataset").unique()),
        "order": ["win", "tie", "loss"],
        "metrics": {},
    }
    colors = [
        look.spec["series"].get(label, {}).get("color", look.color(i))
        for i, label in enumerate(audit["order"])
    ]
    key_text = (
        "采用绿、黄、红三色。"
        if look.source_colors(kind) and colors == look.colors
        else "色值依次为 " + "、".join(colors) + "。"
    )
    for ax, metric in zip(axes, COMBINED):
        scores = table.xs(metric, level="metric")
        delta = scores[names].rsub(scores[ref], axis=0)
        counts = np.stack([(delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum()])
        audit["metrics"][metric] = dict(zip(names, counts.T.tolist()))
        x = np.arange(len(names))
        for i, color in enumerate(colors):
            mono = look.spec["palette"] == "mono"
            ax.bar(
                x,
                counts[i],
                bottom=counts[:i].sum(axis=0),
                color=color,
                hatch=("", "...", "//")[i] if mono else "",
                linewidth=0.25 if mono else 0,
                edgecolor=look.spec["ink"],
            )
        ax.set(
            xlim=(-0.5, len(names) - 0.5),
            ylim=(0, len(scores)),
            xticks=x,
            xticklabels=short,
            ylabel="number of datasets",
        )
        ax.tick_params(labelsize="x-small", length=1.7, axis="both")
        ax.tick_params(axis="x", labelrotation=35 if max(map(len, short)) > 5 else 0)
        ax.set_title(metric, fontsize="small", pad=2.6)
        ax.spines[:].set_visible(False)
    return (
        fig,
        (
            f"朴素贝叶斯下，比较 {len(audit['datasets'])} 个数据集上的 {ref} 与各参照方法。"
            "各方法先平均 5×2 外层折的分数，按作者脚本保留四位小数，再按严格大小判断。"
            f"柱体从下到上依次为胜、平、负的数据集数，{key_text}平局只表示规定精度下相等，并非统计等效。"
        ),
        audit,
    )


def rank_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit least squares on observed support with pointwise paired-bootstrap bands."""
    require(
        x.ndim == y.ndim == 1
        and x.size == y.size
        and x.size >= 3
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "At least three datasets required for association; use finite aligned vectors",
    )
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"correlation": None, "reason": "constant share or rank"}
    grid = np.linspace(x.min(), x.max(), 100)
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.pinv(design) @ y
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(x), size=(BOOTSTRAPS, len(x)))
    replicas = np.einsum("bij,bj->bi", np.linalg.pinv(design[draws]), y[draws])
    lines = replicas[:, :1] + replicas[:, 1:] * grid
    lower, upper = np.percentile(lines, [2.5, 97.5], axis=0)
    r, p = pearsonr(x, y)
    return {
        "correlation": float(r),
        "p_unadjusted": float(p),
        "slope": float(beta[1]),
        "intercept": float(beta[0]),
        "grid": grid.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "singular_resamples": int((np.ptp(x[draws], axis=1) == 0).sum()),
    }


def plot_association(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare score ranks to mutually exclusive minority-type percentages."""
    d = validate(frame, "scope dataset classifier metric " + " ".join(t + "#" for t in TYPES))
    require(
        d.scope.nunique() == 1 and set(d.scope) <= {"train", "published"},
        "Use one scope: train or published (post-hoc table only)",
    )
    for key in TYPES:
        constant(d, "dataset", key)
    profiles = d.drop_duplicates("dataset").set_index("dataset").sort_index()[list(TYPES)]
    require(
        ((profiles >= 0) & (profiles <= 100)).all().all()
        and np.allclose(profiles.sum(axis=1), 100, rtol=0, atol=0.020001),
        "Four minority shares must be percentages summing to 100 (rounding permitted)",
    )
    table = fold_means(d, ref)
    require(
        set(d.classifier) == set(CLASSIFIERS) and set(d.metric) == set(COMBINED),
        "Need four classifiers and three combined metrics",
    )
    ranks = table.rank(axis=1, ascending=False, method="average")[ref]
    fig, axes = plt.subplots(4, 12, layout="constrained", figsize=(19.2, 6.6), squeeze=False)
    audit = {
        "reference": ref,
        "methods": list(table),
        "datasets": list(profiles.index),
        "scope": d.scope.iloc[0],
        "decimals": 4,
        "bootstrap": BOOTSTRAPS,
        "seed": SEED,
        "percent": profiles.to_dict("list"),
        "panels": {},
    }
    for m, metric in enumerate(COMBINED):
        grid = {}
        for i, classifier in enumerate(CLASSIFIERS):
            y = (
                ranks.xs((classifier, metric), level=("classifier", "metric"))
                .reindex(profiles.index)
                .to_numpy()
            )
            entry = {"rank": y.tolist()}
            for j, key in enumerate(TYPES):
                ax = axes[i, m * 4 + j]
                x = profiles[key].to_numpy(dtype=float)
                fit = rank_fit(x, y)
                entry[key] = fit
                line = look.spec["series"].get(key, {})
                color = line.get("color", look.color(j))
                ax.scatter(
                    x,
                    y,
                    s=9,
                    color=color,
                    marker=line.get("marker", "o"),
                    edgecolors="white",
                    linewidths=0.19,
                )
                if fit["correlation"] is not None:
                    ax.fill_between(
                        fit["grid"],
                        fit["lower"],
                        fit["upper"],
                        color=color,
                        alpha=look.spec["band_alpha"],
                        linewidth=0,
                    )
                    ax.plot(
                        fit["grid"],
                        fit["intercept"] + fit["slope"] * np.array(fit["grid"]),
                        color=color,
                        lw=0.86,
                        linestyle=line.get("linestyle", "-"),
                    )
                ax.set_ylim(0.5, len(table.columns) + 0.5)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelsize=6.5, length=2, pad=1)
                ax.set_title(f"{classifier} | {key}", fontsize=7, pad=1.6)
                if j == 0:
                    ax.set_ylabel("rank", fontsize=7)
                else:
                    ax.tick_params(labelleft=False)
                if i == 3:
                    ax.set_xlabel("percentage [%]", fontsize=7)
                if i == 0 and j == 1:
                    ax.text(1.06, 1.37, metric, transform=ax.transAxes, ha="center", fontsize=9)
            grid[classifier] = entry
        audit["panels"][metric] = grid
    scope = (
        "已发表的全数据事后描述，不进入训练或选择"
        if d.scope.iloc[0] == "published"
        else "训练折描述汇总"
    )
    return (
        fig,
        (
            f"按 F-measure、AUC、G-mean 分为三组，每点为一个数据集，共 {len(profiles)} 个。"
            f"横轴为四种少数类类型各自占比（{scope}），纵轴为 {ref} 相对 {len(table.columns)} 种方法的排名，"
            "5×2 外层折次均值保留四位小数，最佳为 1，并列取平均秩。线为最小二乘回归，阴影为按数据集配对自助抽样 "
            "1000 次的逐点 95% 区间。常量面板只画观测。负斜率表示排名数字变小，不能推断因果。"
        ),
        audit,
    )
