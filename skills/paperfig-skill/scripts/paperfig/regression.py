"""Imbalanced regression and matched label-support experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import gaussian_kde, pearsonr

from .data import require, validate
from .panels import complete, frame_axes, integers, ordered
from .style import Look


def plot_label_error(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare supplied per-bin test error with a matched training histogram."""
    d = validate(
        frame,
        "bin# train_n# categorical_error# continuous_error# categorical_n# continuous_n#",
        "bin",
    )
    d = d.sort_values("bin")
    integers(d.train_n)
    for col in ("categorical_n", "continuous_n"):
        integers(d[col], 1)
        require(d[col].nunique() == 1, "The motivating example uses balanced test labels")
    require(
        len(d) >= 3 and d.train_n.nunique() > 1 and (np.diff(d.bin) > 0).all(),
        "Require ordered bins with nonconstant counts",
    )
    require(np.allclose(np.diff(d.bin), d.bin.iloc[1] - d.bin.iloc[0]), "Use equally spaced bins")
    fig, axes = plt.subplots(
        2, 2, figsize=(7.35, 3.62), sharex="col", gridspec_kw={"hspace": 0.075, "wspace": 0.21}
    )
    info = {"bins": d.bin.tolist(), "train_n": d.train_n.tolist(), "correlation": {}}
    width = (d.bin.iloc[1] - d.bin.iloc[0]) * 0.84
    for i, (key, xname) in enumerate(
        [
            ("categorical_error", "Categorical label space (class index)"),
            ("continuous_error", "Continuous label space (target)"),
        ]
    ):
        require(
            d[key].nunique() > 1 and d[key].ge(0).all(),
            "Pearson correlation needs nonconstant errors",
        )
        value = float(pearsonr(d.train_n, d[key])[0])
        info["correlation"][key] = value
        a, b = axes[:, i]
        for ax in (a, b):
            frame_axes(ax, look, True)
            ax.set_axisbelow(True)
            ax.margins(x=0.012)
        a.bar(d.bin, d.train_n, width=width, color=look.color(0), lw=0)
        b.bar(d.bin, d[key], width=width, color=look.color(1), lw=0)
        a.set_title(f"Pearson correlation: {value:.2f}")
        b.set_xlabel(xname + "\n\n" + ("(a) Classification" if not i else "(b) Regression"))
        if not i:
            a.set_ylabel("# of samples")
            b.set_ylabel("Test error")
    return (
        fig,
        (
            "同一训练频数分布下，上为训练计数，下为均衡测试集在各标签上的实测误差。"
            "各列标出频数与误差的 Pearson 相关系数；不同任务的原始误差单位须见实验说明。"
        ),
        info,
    )


def plot_target_surface(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Rebuild five bivariate label surfaces in common units and with a shared scale."""
    d = validate(frame, "series id y1# y2#", "series id")
    names = ordered(d, "series")
    require(
        len(names) == 5 and names[:2] == ["Train", "Test"],
        "Order as Train, Test and three predictors",
    )
    complete(d[d.series != "Train"], "series id")
    require(d.y1.nunique() > 1 and d.y2.nunique() > 1, "Need 2-D variation")
    fig = plt.figure(figsize=(13.62, 2.85), layout="constrained")
    gx, gy = [np.linspace(d[k].min(), d[k].max(), 45) for k in ["y1", "y2"]]
    xx, yy = np.meshgrid(gx, gy)
    coords = np.vstack([xx.ravel(), yy.ravel()])
    densities = {}
    info = {
        "extent": [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])],
        "grid": 45,
        "groups": {},
    }
    for name in names:
        points = d[d.series == name][["y1", "y2"]].to_numpy(float)
        require(
            len(points) >= 3 and np.linalg.matrix_rank(points - points.mean(axis=0)) == 2,
            "Need at least three non-collinear observations per series",
        )
        kde = gaussian_kde(points.T, bw_method="scott")
        z = kde(coords).reshape(xx.shape)
        densities[name] = z
        info["groups"][name] = {
            "scott_factor": float(kde.factor),
            "max_density": float(z.max()),
            "mean": points.mean(axis=0).tolist(),
            "n": len(points),
        }
    zmax = max(float(z.max()) for z in densities.values())
    cmap = plt.get_cmap("coolwarm") if look.source_colors(kind) else look.heatmap()
    for i, (name, z) in enumerate(densities.items()):
        ax = fig.add_subplot(1, 5, i + 1, projection="3d")
        image = ax.plot_surface(
            xx, yy, z, cmap=cmap, vmin=0, vmax=zmax, linewidth=0, antialiased=True
        )
        ax.set_zlim(0, zmax)
        ax.view_init(elev=50, azim=-65)
        ax.tick_params(labelsize="xx-small", pad=-4)
        ax.text2D(0.5, -0.01, name, ha="center", transform=ax.transAxes)
        fig.colorbar(image, ax=ax, shrink=0.43, pad=0.035, aspect=13).ax.tick_params(
            labelsize="xx-small", length=2
        )
    return (
        fig,
        (
            "从左至右为训练真值、测试真值与三个模型输出的二维联合密度。统一网格、视角和色阶；"
            "高斯核与 Scott 带宽为显示约定，分布接近不保证逐样本预测准确。"
        ),
        info,
    )
