"""A controlled reading of the Gaussian panel of LVIS Appendix C.2."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .layout import log_ticks
from .panels import integers, stroke
from .style import Look

FRACTIONS = (0.1, 0.01, 0.001)
SIZES = tuple(round(10 ** (1 + i / 4)) for i in range(16))
TRIALS = 300
DESIGNS = ("fixed", "bernoulli")


def gaussian_ap(positive: np.ndarray, negative: np.ndarray) -> float:
    """Return mean precision at positive ranks for continuous, untied scores."""
    require(len(positive) > 0, "No positive target; average precision is undefined")
    ordered = np.sort(positive)[::-1]
    retrieved = np.arange(1, len(positive) + 1)
    # Each positive rank is its own running count plus higher-scoring negatives.
    higher = len(negative) - np.searchsorted(np.sort(negative), ordered)
    return float(np.mean(retrieved / (retrieved + higher)))


def gaussian_trials(seed: int, design: str = "fixed") -> pd.DataFrame:
    """Draw scores under either the plotted counts or the text's Bernoulli labels."""
    require(design in DESIGNS and seed >= 0, "Use a nonnegative seed and fixed or bernoulli design")
    rng = np.random.default_rng(seed)
    rows = []
    for freq in FRACTIONS:
        for n in SIZES:
            expected = round(n * freq)
            if not expected:
                continue
            for trial in range(1, TRIALS + 1):
                m = expected if design == "fixed" else int(rng.binomial(n, freq))
                ap = (
                    gaussian_ap(rng.normal(1, 1, m), rng.normal(-1, 1, n - m)) if m else "undefined"
                )
                rows.append((design, freq, n, trial, m, ap, seed))
    return pd.DataFrame(rows, columns="design fraction size trial positives ap seed".split())


def subset_ap_summary(frame: pd.DataFrame) -> dict:
    """Audit the entire trial grid and report AP conditional on a positive count."""
    d = validate(frame, "design fraction# size# trial# positives# ap seed#", "fraction size trial")
    require(
        d.design.nunique() == 1 and d.design.iloc[0] in DESIGNS and d.seed.nunique() == 1,
        "Keep one simulation design and one seed",
    )
    for field in ("size", "positives", "trial", "seed"):
        integers(d[field])
    fixed = d.design.iloc[0] == "fixed"
    needed = {(f, n) for f in FRACTIONS for n in SIZES if round(f * n) > 0}
    require(set(zip(d.fraction, d["size"])) == needed, "Use the Gaussian size-frequency grid")
    curves = []
    for freq in FRACTIONS:
        points = []
        for n, block in d.loc[d.fraction == freq].groupby("size"):
            require(
                len(block) == TRIALS and set(block.trial) == set(range(1, TRIALS + 1)),
                "Expected trial IDs 1-300 at every point",
            )
            m = block.positives
            if fixed:
                require(m.eq(round(freq * n)).all(), "Expected rounded, fixed positive counts")
            require(
                (m <= n).all() and (block.ap.eq("undefined") == m.eq(0)).all(),
                "Mark AP undefined exactly when positives=0",
            )
            ap = pd.to_numeric(block.loc[m > 0, "ap"], errors="raise")
            require(len(ap) >= 2, "Need at least two defined AP values per point")
            unit(ap)
            require((ap > 0).all(), "A ranking containing positives has nonzero AP")
            points.append(
                {
                    "size": int(n),
                    "rounded_positives": round(freq * n),
                    "observed_mean_positives": float(m.mean()),
                    "valid": len(ap),
                    "undefined": TRIALS - len(ap),
                    "ap_pct": float(ap.mean() * 100),
                    "se_pp": float(ap.std(ddof=1) * 100 / np.sqrt(len(ap))),
                }
            )
        curves.append({"fraction": freq, "points": points})
    return {
        "seed": int(d.seed.iloc[0]),
        "design": d.design.iloc[0],
        "trials": TRIALS,
        "curves": curves,
        "ap": "mean precision at positive ranks; conditional on positives > 0",
    }


def plot_subset_ap(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Reconstruct the left panel only, keeping fixed and random counts distinct."""
    stats = subset_ap_summary(frame)
    fixed = stats["design"] == "fixed"
    fig, ax = plt.subplots(figsize=(5.48, 3.05), layout="constrained")
    ax.set_xscale("log")
    log_ticks(ax.xaxis)
    for i, curve in enumerate(stats["curves"]):
        group = curve["points"]
        name = f"f = {curve['fraction']:.3f}"
        x = np.array([p["size"] for p in group])
        y = np.array([p["ap_pct"] for p in group])
        se = np.array([p["se_pp"] for p in group])
        line = stroke(look, i, name, marker="o", line=":")
        ax.fill_between(x, y - se, y + se, color=line["color"], alpha=look.spec["band_alpha"])
        ax.plot(x, y, label=name, **line)
        if fixed:
            for p in group[::2]:
                ax.annotate(
                    str(p["rounded_positives"]),
                    (p["size"], p["ap_pct"]),
                    xytext=(0, -4.3),
                    textcoords="offset points",
                    va="top",
                    ha="center",
                    fontsize=7.1,
                )
    ax.set(
        xlabel="Evaluation set size (examples)",
        ylabel="AP (%)",
        yticks=[0, 25, 50, 75, 100],
        ylim=(-4, 102),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", ncol=3, fontsize=7.5, handlelength=1.55)
    policy = (
        "正例数固定为样本量乘以名义频率后四舍五入，隔点标出。"
        if fixed
        else "标签按伯努利分布独立抽取，仅在有正例的试次上求均值及标准误；未定义次数见审计。"
    )
    return (
        fig,
        (
            "高斯模拟：正负分数均值为 1、−1，标准差均为 1；每个规模和频率组合各 300 次。"
            + policy
            + "AP 为正例所在名次的精度均值，阴影为正负一个样本标准误。"
            "左图协议的独立模拟，不含原文另一面板未公开的经验分数分布；不是检测器的插值 AP。"
        ),
        stats,
    )
