"""Synthetic examples for graph, open-world, exposure and regression panels."""

from __future__ import annotations

from itertools import product

import numpy as np

from .domain_examples import example
from .graph_experiments import MARGIN_METHODS


def _graph_examples(rng: np.random.Generator) -> dict:
    """Construct matched conflict scores and repeated ablation measurements."""
    topology, margins = [], []
    for graph, center in zip(["CORA", "CiteSeer", "PubMed"], [0.795, 0.65, 0.76]):
        for split, conflict in enumerate(rng.uniform(0.2, 0.9, 100)):
            for model, (slope, offset) in zip(
                ["GCN", "GAT", "PPNP"], [(0.06, 0), (0.026, -0.005), (0.049, 0.003)]
            ):
                score = center + offset + (0.45 - conflict) * slope + rng.normal(0, 0.009)
                topology.append((graph, model, f"p{split:02}", conflict, score))
    for graph, rho, base in [("Cora-GCN", 10, 0.687), ("Chameleon-GCN", 5, 0.38)]:
        for repeat in range(10):
            diff = rng.normal(0, 0.01)
            for j, method in enumerate(MARGIN_METHODS):
                v = base + diff + j * (0.014 if rho == 5 else 0.005)
                margins.append(
                    (
                        graph,
                        rho,
                        method,
                        repeat,
                        v + rng.normal(0, 0.006),
                        v - 0.002 + rng.normal(0, 0.006),
                    )
                )
    return {
        "topology_sweep": example(
            topology,
            "dataset method partition conflict weighted_f1",
            "三图各 100 个模拟训练集，输入冲突量与加权 F1",
        ),
        "graph_margin": example(
            margins, "dataset rho method repeat bacc f1", "两张图、三种间隔处理、十次配对模拟"
        ),
    }


def profile_examples(seed: int) -> dict:
    """Use a dedicated generator so other examples do not change."""
    rng = np.random.default_rng(seed + 302)
    result = _graph_examples(rng)
    errors, mix, popularity, moments = [], [], [], []
    for j, name in enumerate(["OE", "Energy", "PASCL"]):
        for label in range(10):
            n = int(500 * np.exp(-0.35 * label))
            rejected = rng.poisson(12 + label * 19 + j * 3)
            accepted = rng.poisson(295 * np.exp(-0.34 * label) + 3 * j)
            errors.append((name, f"C{label}", n, rejected, accepted))
    for j, name in enumerate(["AUTO", "AdaOOD", "AdaptOD"]):
        for k, x in product(range(6), [0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1]):
            auc = 0.758 + (0.022 + j * 0.012) * (1 - np.exp(-x * (25 + 20 * j))) + 0.01 * x
            mix.append((name, f"S{k + 1}", x, auc + 0.005 * k + rng.normal(0, 0.002)))
    for name, n, power in [("Movies", 3670, 0.61), ("Courses", 29780, 0.8)]:
        for j in range(1, n + 1):
            count = int(25000 * j ** (-power))
            popularity.append((name, f"I{j}", count))
    for age in range(101):
        size = int(8 + 460 * np.exp(-(((age - 34) / 21) ** 2)))
        vector = np.linspace(0.1, 0.8, 12)
        mu = np.cos(vector + age * vector * 0.025) + 0.72 + rng.normal(0, 0.43 / np.sqrt(size), 12)
        var = (
            0.08
            + np.square(np.sin(1.7 * vector + age * 0.025))
            + rng.uniform(0, 1 / np.sqrt(size), 12)
        )
        moments.extend((age, size, j, m, v) for j, (m, v) in enumerate(zip(mu, var)))
    result.update(
        {
            "ood_errors": example(
                errors,
                "method label train_n id_rejected ood_accepted",
                "10 个已知类及三种方法的模拟错拒、误收计数",
            ),
            "ood_adapt": example(
                mix, "method ood_set ood_fraction auc", "六组模拟检测 AUC，混合比例不等距"
            ),
            "popularity": example(
                popularity, "dataset item ratings", "两组幂律模拟评分条数，不含用户记录"
            ),
            "feature_cosine": example(
                moments,
                "age train_n component mean variance",
                "逐岁模拟 12 维特征统计向量，锚点为 30 岁",
            ),
        }
    )
    return result
