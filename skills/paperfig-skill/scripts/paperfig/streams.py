"""Online evaluation and multiclass drift, with no implicit shuffling or pooling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.signal import lfilter

from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look

SCENARIOS = ("abrupt-high", "abrupt-low", "gradual-high", "gradual-low")


def segment_recall(
    truth: np.ndarray, pred: np.ndarray, positive: int, resets: tuple[int, ...]
) -> tuple:
    """Return prefix recall within each evaluation period; unseen class starts at 0."""
    require(truth.shape == pred.shape and truth.ndim == 1, "Unaligned prequential labels")
    result = np.empty(len(truth), float)
    support = np.empty(len(truth), int)
    for lo, hi in zip((0, *resets), (*resets, len(truth))):
        mask = truth[lo:hi] == positive
        count = mask.cumsum()
        hits = (mask & (pred[lo:hi] == positive)).cumsum()
        result[lo:hi] = hits / np.maximum(1, count)
        support[lo:hi] = count
    return result, support


def plot_prequential(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Evaluate every run before averaging; reset the metrics, never the model."""
    d = validate(frame, "scenario method repeat step# truth# prediction#")
    complete(d, "scenario method repeat step")
    constant(d, "scenario repeat step", "truth")
    require(
        set(d.scenario) == set(SCENARIOS) and set(d.step) == set(range(1, 1001)),
        "Require four scenarios with steps 1–1000",
    )
    require(set(d.truth) == {0, 1} and set(d.prediction) <= {0, 1}, "Use binary labels")
    names = ordered(d, "method")
    fig, axes = panels(8, 2, (3.57, 2.36), look)
    info = {"repeats": d.repeat.nunique(), "scenarios": {}}
    for j, scenario in enumerate(SCENARIOS):
        block = d[d.scenario == scenario]
        gradual = scenario.startswith("gradual")
        resets = (500, 800) if gradual else (500,)
        report = {"reset_after": list(resets), "methods": {}}
        info["scenarios"][scenario] = report
        title = (
            ("Gradual" if gradual else "Abrupt")
            + " Change with "
            + scenario.split("-")[1].title()
            + " Severity"
        )
        for i, m in enumerate(names):
            sub = block[block.method == m].sort_values("step")
            repeated = list(sub.groupby("repeat", sort=False))
            report["methods"][m] = {}
            for col, target in enumerate((1, 0)):
                ax = axes[2 * j + col]
                results = [
                    segment_recall(b.truth.to_numpy(), b.prediction.to_numpy(), target, resets)
                    for _, b in repeated
                ]
                means = np.mean([a for a, _ in results], axis=0)
                missing = np.sum([c == 0 for _, c in results], axis=0)
                label = "Positive" if target else "Negative"
                report["methods"][m][label] = {
                    "mean": means.tolist(),
                    "runs_before_first_observation": missing.tolist(),
                }
                style = stroke(look, i, m, marker="", line=("--", "-.", "-", ":")[i % 4])
                ax.plot(
                    np.arange(1, 1001), means, label=m, **style, lw=look.spec["line_width"] * 0.73
                )
                ax.set(
                    xlabel="Time Steps",
                    ylabel=label + " Class Recall",
                    xlim=(0, 1000),
                    ylim=(0, 1.005),
                )
                ax.set_title(title, pad=3, fontsize="medium")
        legend(axes[2 * j], loc="lower right", fontsize="x-small")
        legend(axes[2 * j + 1], loc="lower left", fontsize="x-small")
    return (
        fig,
        (
            f"左列正类、右列负类，均为先预测再训练的分段累计召回率，按 {d.repeat.nunique()} 次运行等权平均。"
            "突变在第 500 步后、渐变在第 500 和 800 步后重置评价计数；段内尚未见该类时按初始值 0 绘制。"
        ),
        info,
    )


def plot_stream(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Geometric mean of local class recalls at the supplied measurement points."""
    d = validate(frame, "scenario method step# class recall#")
    unit(d.recall)
    integers(d.step)
    scenarios = list(d.groupby("scenario", sort=False))
    fig, axes = panels(len(scenarios), 2, (3.85, 3.83), look)
    info = {}
    for j, (name, block) in enumerate(scenarios):
        complete(block, "method step class")
        require(block["class"].nunique() >= 3, "This is the multi-class stream recipe")
        steps = np.sort(block.step.unique())
        checkpoints = [int(steps[0]), 70000, 100000, int(steps[-1])]
        require(
            steps[0] < 70000 and steps[-1] > 100000 and set(checkpoints) <= set(steps),
            "Need start, 70000, 100000 and end observations",
        )
        methods = ordered(block, "method")
        require(2 <= len(methods) <= 5, "Use two to five methods")
        table = block.pivot(index="step", columns=["method", "class"], values="recall")
        stats = {}
        ax = axes[j]
        for i, m in enumerate(methods):
            data = table[m].to_numpy()
            # A truly zero recall makes the geometric mean zero, not epsilon.
            geom = np.exp(np.log(np.where(data > 0, data, 1.0)).mean(axis=1))
            geom[(data == 0).any(axis=1)] = 0
            stats[m] = dict(zip(steps.astype(int).astype(str), geom.tolist()))
            ax.plot(
                steps / 1000,
                geom,
                label=m,
                **stroke(look, i, m, marker=("o", "s", "^", "*", "D")[i]),
                lw=0.68,
                ms=look.spec["marker_size"] * 0.8,
            )
        info[name] = stats
        ax.set(
            xlabel=f"Learning evaluation instances (×1000)\n({chr(97 + j)}) {name}",
            ylabel="GMean",
            ylim=(0, 1.02),
        )
        ax.tick_params(labelsize="small")
        cells = [[f"{stats[m][str(step)]:.4f}" for m in methods] for step in checkpoints]
        table_artist = ax.table(
            cellText=cells,
            colLabels=methods,
            rowLabels=["start", "pre-drift", "post-drift", "end"],
            cellLoc="center",
            bbox=[0.25, 1.035, 0.74, 0.33],
        )
        for (r, c), cell in table_artist.get_celld().items():
            cell.set_linewidth(0.35)
            cell.set_edgecolor(look.spec["grid_color"])
            if r == 0 and c >= 0:
                cell.get_text().set_color(stroke(look, c, methods[c])["color"])
    return (
        fig,
        "各时间点对全部类别局部召回率计算几何均值，表中分别为起点、7 万步、10 万步和终点。单个类别召回率为零时该时刻 G-mean 为零。",
        info,
    )


def fading_score(truth: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, int]:
    """Fade every cell at each observed step, then take the geometric mean."""
    y, pred = np.asarray(truth), np.asarray(prediction)
    require(
        y.ndim == 1
        and y.shape == pred.shape
        and set(np.unique(y)) == {0, 1}
        and np.isin(pred, [0, 1]).all(),
        "Need aligned binary predictions and both classes",
    )
    begin = max(int(np.argmax(y == k)) for k in (0, 1))
    score = np.ones(y.size, dtype=float)
    for k in (0, 1):
        is_class = y == k
        weight = lfilter([1.0], [1.0, -0.995], is_class.astype(float))
        hits = lfilter([1.0], [1.0, -0.995], (is_class & (pred == k)).astype(float))
        require((weight[begin:] > 0).all(), "Decayed class support underflow")
        score[begin:] *= hits[begin:] / weight[begin:]
    return np.sqrt(score[begin:]), begin


def plot_decayed(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Align prequential evaluations on the same three immutable stream histories."""
    d = validate(frame, "dataset method repeat step# truth# prediction#")
    integers(d.step, 1)
    datasets, methods = ordered(d, "dataset"), ordered(d, "method")
    n = d.repeat.nunique()
    require(len(datasets) == len(methods) == 3, "Supply three streams and three methods")
    require(set(d.prediction) <= {0, 1} and set(d.truth) == {0, 1}, "Use binary observations")
    constant(d, "dataset step", "truth")
    fig, axes = panels(3, 3, (3.57, 2.96), look)
    info = {"decay": 0.995, "repeats": n, "streams": {}}
    for ax, name in zip(axes, datasets):
        data = d[d.dataset == name]
        complete(data, "method repeat step")
        require(
            set(data.method) == set(methods) and data.repeat.nunique() == n,
            "Every stream must include all methods and repeats",
        )
        x = np.sort(data.step.unique())
        require(np.all(np.diff(x) == 1), "Time gaps change the decay rate")
        record = {"first_input": int(x[0]), "last_input": int(x[-1]), "mean": {}}
        info["streams"][name] = record
        for j, method in enumerate(methods):
            runs = data.loc[data.method == method].sort_values("step").groupby("repeat", sort=False)
            total = np.zeros(len(x), dtype=float)
            for _, block in runs:
                scores, start = fading_score(block.truth.to_numpy(), block.prediction.to_numpy())
                total[start:] += scores
            require(len(x) - start >= 2, "Need at least two evaluable time points")
            values = total[start:] / n
            record["first_evaluable"] = int(x[start])
            record["mean"][method] = values.tolist()
            ax.plot(
                x[start:],
                values,
                label=method,
                lw=0.86,
                **stroke(look, j, method, marker="", line=("--", ":", "-")[j]),
            )
        ax.set_title(name, fontsize="medium", fontweight="bold", pad=3)
        ax.set(xlabel="Time step", ylabel="Prequential G-mean", ylim=(0, None), xlim=(0, x[-1]))
        ax.tick_params(direction="in", right=True, top=True, length=2.7)
        legend(ax, loc="best", fontsize="x-small")
    return (
        fig,
        (
            f"三条数据流分别按先预测、后更新的顺序评价。四个混淆计数在每个时间步衰减至原来的 0.995，"
            f"再加入本次观测。逐次计算两类召回率的几何平均，再对 {n} 次运行等权平均。"
            "两类均出现前不画点；从输入的第一步开始计数，预热段须在上游对齐并排除。"
        ),
        info,
    )
