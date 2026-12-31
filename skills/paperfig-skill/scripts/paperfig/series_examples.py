"""Reproducible simulated time-series experiments, independent of paper data."""

from __future__ import annotations

import numpy as np

from .domain_examples import example
from .rank_entropy import METRICS


def _events(rng: np.random.Generator) -> dict:
    """Generate predictions with gaps as well as unrelated false alarms."""
    ranges, tracks, sweep, timeline, traces = [], [], [], [], []
    for i in range(8):
        t = np.arange(420)
        truth = np.zeros(len(t), int)
        for start, length in [
            (53 + i * 13, 1 if i % 2 == 0 else 12),
            (246 - i * 6, 36),
            (332, 3 + i),
        ]:
            truth[start : start + length] = 1
        signal = 0.22 * rng.normal(size=len(t)) + 0.6 * np.sin(t / (1.7 + i))
        signal += truth * (2 if i % 3 == 0 else -0.7)
        dataset = f"Stream {i + 1}"
        traces.extend((dataset, "unit-1", "X", int(j), v, y) for j, v, y in zip(t, signal, truth))
        pred = np.zeros(len(t), int)
        pred[40:45] = 1
        pred[53 + i * 13 : 54 + i * 13 + i * 3] = 1
        pred[246 - i * 6 + i * 3 : 246 - i * 6 + 30] = 1
        pred[260 - i * 6] = 0
        if i % 3:
            pred[332:336] = 1
        if i < 5:
            ranges.extend(
                (f"Set {i + 1}", "Detector A", j, y, p) for j, y, p in zip(t, truth, pred)
            )
    x = np.arange(220)
    truth = ((x >= 81) & (x < 146)).astype(int)
    raw = rng.normal(10, 0.78, len(x)) + 1.9 * np.sin(x * 0.34)
    raw[104:125] = rng.uniform(1, 3, 21)
    rule = (raw < 4).astype(int)
    alerts = np.ones(len(x), int)
    alerts[103:126:2] = 0
    for i, y in enumerate(truth):
        timeline.append((i, raw[i], y, rule[i], alerts[i], 4, 96, 134))
        tracks.append(("Detector A", i, y, 0.12 + 0.74 * y + rng.uniform(-0.08, 0.08), 0.55))
        score = rng.uniform(0.05, 0.67)
        if i in (86, 121):
            score = 0.97
        tracks.append(("Detector B", i, y, score, 0.91))
    t = np.arange(1650)
    y = np.zeros(len(t), int)
    for i in range(12):
        start = 25 + 132 * i
        y[start : start + 8 + 3 * i] = 1
    for name in ("Detector A", "Random"):
        if name == "Detector A":
            scores = rng.normal(0.14 + 0.64 * y, 0.165, len(t))
            threshold = 0.55
        else:
            scores = rng.random(len(t))
            threshold = 0.915
        sweep.extend((name, i, label, z, threshold) for i, label, z in zip(t, y, scores))
    return {
        "range_scores": example(
            ranges,
            "dataset method step truth prediction",
            "同一模拟检测器在五条连续序列上的逐点预测",
        ),
        "pa_trace": example(
            tracks, "method step truth score threshold", "同一模拟异常段，两个固定阈值的事后评价"
        ),
        "pa_sweep": example(
            sweep, "method step truth score threshold", "模拟验证集，分数阈值均已固定"
        ),
        "event_timeline": example(
            timeline,
            "step value truth trivial prediction threshold zoom_start zoom_stop",
            "模拟传感器与低值规则，局部窗口为 [96, 134)",
        ),
        "series_examples": example(
            traces, "dataset series channel step value truth", "八条模拟序列，事先指定通道 X"
        ),
        "zone_scores": example(
            [(i / 1000,) for i in range(1, 1000)],
            "proportion",
            "连续单位区间上的理论示意，非模型观测",
        ),
    }


def _pa_conditions(rng: np.random.Generator) -> dict:
    """Show analytical, aggregate and window-level inputs separately."""
    pairs = []
    windows = []
    for i, name in enumerate(("Set A", "Set B")):
        for j in range(8):
            raw = 0.08 + 0.085 * j + rng.uniform(0, 0.035)
            adjusted = (0.95 - 0.022 * j if not i else 0.26 + 0.089 * j) + rng.uniform(
                -0.045, 0.045
            )
            pairs.append((name, f"M{j + 1}", raw, max(raw, adjusted)))
    for i in range(5):
        for w in (5, 15, 20, 30, 50, 75, 100, 125, 160, 180, 200, 250):
            value = 0.74 - 0.127 * i + 0.04 * np.cos(w / (33 + i * 3)) + 0.006 * rng.normal()
            windows.append((f"Set {i + 1}", w, value))
    models = [
        ("figure", 0.05, n, t / 1000)
        for n in (100, 500, 1000, 2000, 5000)
        for t in range(880, 1001)
    ]
    return {
        "pa_correlation": example(pairs, "dataset method f1 f1_pa", "两个模拟基准、同一组八种方法"),
        "window_fone": example(
            windows, "dataset window f1", "五个模拟基准的输入窗口范数得分汇总，逐点 F1"
        ),
        "uniform_pa": example(
            models, "design prevalence length threshold", "按图示重建的均匀随机分数路径，非模型实测"
        ),
    }


def _benchmarks(rng: np.random.Generator) -> dict:
    """Build common observations for the rank and prevalence views."""
    scores, groups, ratio, matched, runtime = [], [], [], [], []
    for number, (dataset, count, n) in enumerate([("Set U", 12, 96), ("Set M", 9, 70)]):
        strengths = rng.normal(0.025, 0.155, count)
        for i in range(n):
            series = f"S{i + 1:03}"
            length = int(rng.integers(1200, 120000))
            prevalence = 10 ** rng.uniform(-3.2, -0.5)
            n_positive = max(2, round(prevalence * length))
            events = 1 if i % 3 == 0 else 2
            point = int(i % 4 == 0)
            seq = int(not point or events > 1)
            values = []
            for j in range(count):
                value = (
                    0.245
                    + strengths[j]
                    + (0.28 + 0.66 * (j % 4)) * prevalence
                    + rng.normal(0, 0.184)
                )
                if point:
                    value += 0.18 * np.cos(j)
                v = float(np.clip(value, 0.001, 0.999))
                values.append(v)
                method = f"M{j + 1:02}"
                scores.append((dataset, series, method, v))
                seconds = 10 ** (-1.68 + 0.35 * j + 0.21 * number) * rng.lognormal(0, 0.36)
                runtime.append((dataset, series, method, "CPU" if j < 7 else "GPU", seconds))
                if not number:
                    groups.append((series, method, point, seq, events, v))
                    ratio.append((series, method, length, n_positive, v))
            if not number:
                baseline = values[0]
                candidate = float(np.clip(baseline + rng.normal(0.019, 0.057), 0, 1))
                matched.append((series, "Zero-shot", "Fine-tuned", baseline, candidate))
    return {
        "series_leaders": example(
            scores, "dataset series method vus_pr", "两个独立模拟基准，完整方法池的 VUS-PR"
        ),
        "series_ranks": example(
            scores, "dataset series method vus_pr", "两组模拟逐序列 VUS-PR，假设同组内各序列独立"
        ),
        "series_groups": example(
            groups,
            "series method point_event sequence_event events vus_pr",
            "模拟基准 Set U，部分序列同时含单点和连续事件",
        ),
        "anomaly_ratio": example(
            ratio,
            "series method steps anomaly_steps vus_pr",
            "模拟基准 Set U 的异常点频率和 VUS-PR",
        ),
        "vus_pair": example(
            matched,
            "series baseline candidate baseline_vus candidate_vus",
            "两个模拟变体的逐序列 VUS-PR，预先指定纵轴较好",
        ),
        "series_runtime": example(
            runtime,
            "dataset series method device seconds",
            "模拟的单 CPU 进程或单 GPU 训练及推断总秒数",
        ),
    }


def _entropy(rng: np.random.Generator) -> dict:
    """Make all 13 measures available for every method, run and sequence."""
    rows = []
    for i, dataset in enumerate(("Group A", "Group B", "Group C")):
        for j in range(8 + i):
            for k in range(5):
                for h, metric in enumerate(METRICS):
                    center = (
                        0.45
                        + (k - 2) * 0.046
                        + 0.06 * np.cos(i + k)
                        + rng.normal(0, 0.132 - 0.008 * h)
                    )
                    for run in range(1, 11):
                        value = float(np.clip(center + 0.03 * rng.normal(), 0, 1))
                        rows.append(
                            (dataset, f"S{j}", f"M{k + 1}", metric, run, value, int(i == 2))
                        )
    return {
        "rank_entropy": example(
            rows,
            "dataset series method metric run value focus",
            "三个模拟数据集，重复十次，右侧为 Group C",
        )
    }


def time_series_examples(seed: int) -> dict:
    """Keep the figure family's seed independent of other domains and filters."""
    generators = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, 2024]).spawn(4)]
    return {
        **_events(generators[0]),
        **_pa_conditions(generators[1]),
        **_benchmarks(generators[2]),
        **_entropy(generators[3]),
    }
