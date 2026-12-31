"""Deterministic fixtures for the rule, supervision and generation recipes."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.stats import norm

from .domain_examples import example
from .incremental import CIL_SCENARIOS


def local_examples(rng: np.random.Generator) -> dict:
    """Keep raw leaf supports, explicit outcomes and ensemble observations distinct."""
    rules, outcomes, pairs = [], [], []
    for repeat in range(5):
        for i, count in enumerate([*rng.integers(2, 95, 119), 100, 150, 200]):
            n = int(rng.poisson(count * 0.5 + 3))
            errors = int(rng.binomial(n, 0.06 + 0.35 * np.exp(-count / 52)))
            rules.append((repeat, i, int(count), n, errors))
    for ds, classifier, j in product(range(28), ("MLP", "SVM", "C4.5", "KNN"), range(14)):
        win = rng.uniform(0.38, 0.86)
        decision = rng.choice(["win", "tie", "loss"], p=[win, 0.1, 0.9 - win])
        outcomes.append((f"D{ds + 1:02d}", classifier, "Control", f"M{j + 1}", decision))
    for ds, j, k in product(("D1", "D2"), range(7), range(10)):
        agreement = np.clip(rng.normal(0.88 - j * 0.106, 0.134), -1, 1)
        scores = np.clip(
            rng.normal([0.81, 0.67, 0.54], [0.065, 0.09, 0.13]) + 0.08 * agreement, 0, 1
        )
        pairs.append((ds, f"M{j + 1}", k, agreement, *scores))
    return {
        "rule_coverage": example(
            rules,
            "repeat rule train_correct test_n errors",
            "五次模拟树叶统计；每个测试样本仅归入一个叶子",
        ),
        "win_stack": example(
            outcomes,
            "dataset classifier control method outcome",
            "模拟 28 个数据集的离散判定，未执行显著性检验",
        ),
        "kappa_plane": example(
            pairs,
            "dataset method point kappa auc gmean f1",
            "模拟已配对的多样性与性能记录，不代表真实集成结果",
        ),
    }


def continual_examples(rng: np.random.Generator) -> dict:
    """Provide moment logs, never hypothetical negative examples in PU training."""
    risk, classes = [], []
    for j, model in enumerate(("Linear", "MLP")):
        for learner in ("PN", "uPU") if not j else ("PN", "uPU", "nnPU"):
            for epoch in range(0, 501, 5):
                scale = 1 - np.exp(-epoch / (165 if not j else 65))
                pos = 0.515 - (0.25 + 0.24 * j) * scale
                pn, pn_neg, un = None, None, None
                if learner == "PN":
                    pn = 0.515 - (0.206 + 0.22 * j) * scale
                    test = 0.515 - (0.167 + 0.117 * j) * scale
                else:
                    pn_neg = 1 - pos
                    un = (
                        0.5
                        - scale * (0.16 + 0.09 * j)
                        - (0.031 if j and learner == "uPU" else 0) * epoch / 500
                    )
                    if learner == "nnPU":
                        un = 0.5 - 0.068 * scale
                    test = 0.515 - (0.306 + 0.058 * j) * scale
                    if j and learner == "uPU":
                        test += 0.235 * (epoch / 500) ** 1.1
                risk.append(
                    (model, learner, epoch, 0.5, pos, pn, pn_neg, un, test + 0.005, test - 0.005)
                )
    for i, scenario in enumerate(CIL_SCENARIOS):
        for j in range(5):
            for seen in range(50, 101, 5):
                prob = 0.75 - 0.14 * i + 0.013 * j - (seen - 50) * (0.006 - j * 0.00038)
                if i == 2:
                    prob += rng.normal(0, 0.036)
                for cls in range(seen):
                    classes.append((scenario, f"M{j + 1}", seen, cls, rng.binomial(100, prob), 100))
        for cls in range(100):
            classes.append(
                (scenario, "Joint", 100, cls, rng.binomial(100, 0.685 if i == 0 else 0.37), 100)
            )
    return {
        "pu_risk": example(
            risk,
            "model learner epoch prior pos_pos neg_neg pos_neg unl_neg test_pos test_neg",
            "模拟有界代理损失分量，测试时有完整真值；仅展示负经验风险现象",
        ),
        "incremental": example(
            classes,
            "scenario method seen class correct total",
            "模拟 100 类任务，初始 50 类，此后每个任务新增 5 类，阶段内各类别测试数均为 100",
        ),
    }


def generation_examples(rng: np.random.Generator) -> dict:
    """Simulate an annotation histogram and a one-dimensional Gaussian diffusion."""
    counts, fields = [], []
    for i, name in enumerate(("Train", "G1", "G2", "G3", "G4")):
        weights = np.geomspace(1, (0.01, 0.02, 0.03, 0.72, 0.94)[i], 10)
        if i >= 3:
            rng.shuffle(weights)
        n = 50000 if i else 12400
        fid = (None, 37.46, 40.62, 47.83, 34.47)[i]
        for k, count in enumerate(rng.multinomial(n, weights / weights.sum())):
            counts.append((name, k + 1, count, fid))
    x = np.linspace(-5, 10, 111)
    for group, means, sd in (("Tail", [1.0, 5.0], 0.82), ("Head", [3.0], 1.2)):
        for t in np.linspace(0, 5, 80):
            centers = np.exp(-t / 2) * np.asarray(means)
            var = np.exp(-t) * sd**2 + 1 - np.exp(-t)
            kernels = norm.pdf(x[:, None], centers, np.sqrt(var))
            density = kernels.mean(axis=1)
            target = ((centers - x[:, None]) * kernels).mean(axis=1) / (var * density)
            for y, p, score in zip(x, density, target):
                factor = (y - 2.5 * np.exp(-t / 2)) / 8
                delta = (0.14 + 0.44 * (1 - np.exp(-t))) * factor
                shift = 0.16 * np.tanh(y - 2) * (1 - np.exp(-t)) if group == "Tail" else 0
                fields.append((group, t, y, p, score, score + delta, score + delta + shift))
    return {
        "generated_mix": example(
            counts,
            "series class count fid",
            "模拟类别计数与单独提供的示例 FID，未生成图像也未运行特征提取",
        ),
        "diffusion_field": example(
            fields,
            "group time x density target_score mutual_score vanilla_score",
            "一维高斯混合扩散示例，真得分解析计算，预测误差人为设置，未训练扩散模型",
        ),
    }


def further_examples(seed: int) -> dict:
    """Use independent random streams so one experiment cannot change another."""
    return {
        **local_examples(np.random.default_rng(seed + 801)),
        **continual_examples(np.random.default_rng(seed + 802)),
        **generation_examples(np.random.default_rng(seed + 803)),
    }
