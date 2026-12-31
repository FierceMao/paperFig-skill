"""Independent checks of the tabular figures, estimands and data boundaries."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import tempfile
import unittest

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import figures
from paperfig import (
    climb,
    diagnostics,
    diversity_study,
    mc_geometry,
    mc_noise,
    rb_scores,
    simplicial,
)
from paperfig.data import load_csv
from paperfig.mc_examples import mc_examples
from paperfig.simplicial_examples import simplicial_examples
from paperfig.style import resolve
from paperfig.tabular_examples import tabular_examples
import prepare_climb
import prepare_mcccr
import prepare_rbccr
import prepare_simplicial
import simulate_diversity


class TabularTests(unittest.TestCase):
    """Test with generated inputs only; do not download or ship source data."""

    @classmethod
    def setUpClass(cls) -> None:
        plt.switch_backend("Agg")
        cls.samples = {**tabular_examples(173), **mc_examples(173), **simplicial_examples(173)}

    def tearDown(self) -> None:
        plt.close("all")

    def frame(self, kind: str) -> pd.DataFrame:
        """Return a fresh table so a corruption test cannot leak into another case."""
        return self.samples[kind][0].copy()

    def draw(self, kind: str, data: pd.DataFrame, ref: str = "", **options) -> tuple:
        """Exercise the same renderer registration and style context as the CLI."""
        look = resolve(kind, **options)
        with mpl.rc_context(look.rc()):
            return figures.PLOTS[kind](data, kind, ref, look)

    def test_ir_bin_edges_and_sample_limit(self) -> None:
        np.testing.assert_array_equal(climb.strata(pd.Series([2.01, 5, 10, 50])), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            climb.strata(pd.Series([2, 5]))

    def test_perturbations_share_one_baseline_and_need_all_cells(self) -> None:
        d = self.frame("climb_robust")
        groups, means, size = climb.perturbation_means(d)
        self.assertEqual((len(groups), size), (6, 16))
        bases = [m["Base"][0] for m in means.values()]
        np.testing.assert_allclose(bases, bases[0])
        for bad in (d.iloc[1:], pd.concat([d, d.iloc[:1]]), d.assign(dataset="pooled")):
            with self.assertRaises(ValueError):
                climb.perturbation_means(bad)

    def test_scatter_labels_do_not_intersect(self) -> None:
        for kind in ("climb_bac_time", "climb_fone_time"):
            d = self.frame(kind)
            fig, _, stats = self.draw(kind, d, "Base", palette="mono")
            fig.canvas.draw()
            self.assertEqual(len(stats), 4)
            for ax in fig.axes:
                boxes = [s.get_window_extent() for s in ax.texts if s.get_text()]
                self.assertGreaterEqual(len(boxes), d.method.nunique())
                self.assertFalse(any(a.overlaps(b) for a, b in combinations(boxes, 2)))

    def test_hard_label_identities_and_unrounded_ranks(self) -> None:
        d = rb_scores.checked(self.frame("rb_radar"), "method")
        self.assertLess(max(rb_scores.metric_errors(d, "method").values()), 1e-12)
        ranks = rb_scores.average_ranks(d)
        self.assertIn("None", ranks)
        np.testing.assert_allclose(ranks.sum(axis=1), 28)
        np.testing.assert_allclose(rb_scores.average_ranks(d.assign(value=0.5)), 4.0)
        d.loc[d.metric == "AUC", "value"] = 0.0
        with self.assertRaisesRegex(ValueError, "hard predictions"):
            rb_scores.metric_errors(d, "method")

    def test_rb_splits_and_energy_levels(self) -> None:
        for kind, key in (("rb_radar", "method"), ("rb_energy", "energy")):
            d = self.frame(kind)
            with self.assertRaises(ValueError):
                rb_scores.checked(d.iloc[:-1], key)
            with self.assertRaises(ValueError):
                rb_scores.checked(d.assign(fold=d.fold + 1), key)
        with self.assertRaises(ValueError):
            rb_scores.checked(d.assign(energy=0.1), "energy")

    def test_preserve_seeds_and_originals(self) -> None:
        for kind, mask in (
            ("rb_spheres", "role == 'synthetic'"),
            ("rb_regions", "role == 'majority' and region == 'H'"),
            ("rb_methods", "role == 'minority' and method == 'SMOTE'"),
            ("mc_comparison", "role == 'majority' and method == 'S-SMOTE'"),
            ("mc_binary", "role == 'synthetic'"),
        ):
            with self.subTest(kind=kind):
                d = self.frame(kind)
                d.loc[d.query(mask).index[0], "x"] = 100.0
                with self.assertRaises(ValueError):
                    self.draw(kind, d)

    def test_conover_with_ties_matches_independent_reference(self) -> None:
        scores = pd.DataFrame(
            [[5, 3, 1], [9, 8, 2], [5, 2, 2], [7, 8, 3], [6, 4, 5], [4, 1, 1]],
            columns=list("ABC"),
        )
        result = simplicial.conover(scores)
        np.testing.assert_allclose(list(result["ranks"].values()), [7 / 6, 13 / 6, 8 / 3])
        # scikit-posthocs posthoc_conover_friedman, upper triangle AB, AC, BC.
        np.testing.assert_allclose(
            [row["raw"] for row in result["pairs"]],
            [0.020882410865328615, 0.0021175848417421925, 0.20086856086704305],
            rtol=1e-11,
        )
        np.testing.assert_allclose(
            [row["holm"] for row in result["pairs"]],
            [0.04176482173065723, 0.006352754525226578, 0.20086856086704305],
            rtol=1e-11,
        )
        with self.assertRaises(ValueError):
            simplicial.conover(scores * 0)

    def test_nonrejection_is_not_transitive(self) -> None:
        pairs = [
            {"first": a, "second": b, "holm": p}
            for a, b, p in [("A", "B", 0.1), ("B", "C", 0.2), ("A", "C", 0.001)]
        ]
        self.assertEqual(simplicial._groups(list("ABC"), pairs), [(0, 0, 1), (1, 1, 2)])
        scores = pd.DataFrame(
            [[0.9, 0.6, 0.5], [0.5, 0.9, 0.6], [0.6, 0.5, 0.9]],
            columns=list("ABC"),
        )
        d = scores.rename_axis("dataset").reset_index().melt(id_vars="dataset", var_name="method")
        _, _, info = self.draw("simple_fone", d.assign(metric="F1"))
        self.assertAlmostEqual(info["omnibus_p"], 1)
        self.assertEqual(info["bars"], [])

    def test_mcc_may_be_negative_but_f1_may_not(self) -> None:
        d = self.frame("simple_mcc")
        d.loc[0, "value"] = -0.6
        self.draw("simple_mcc", d)
        with self.assertRaises(ValueError):
            self.draw("simple_fone", d.assign(metric="F1"))
        with self.assertRaises(ValueError):
            self.draw("simple_mcc", d.iloc[:14].assign(dataset="published_rank:KNN"))

    def test_sweep_checks_triangular_support_and_shared_baseline(self) -> None:
        d = self.frame("simple_sweep")
        i = d.index[(d.k == 5) & (d.p == 4)][0]
        with self.assertRaises(ValueError):
            simplicial.sensitivity(d.drop(index=i))
        d.loc[i, "smote_f1"] = 0
        with self.assertRaises(ValueError):
            simplicial.sensitivity(d)

    @staticmethod
    def distances() -> pd.DataFrame:
        """Build two trials for which the two normalizations differ."""
        return pd.DataFrame(
            [
                (n, rule, i, n, z, f)
                for n in (8, 10)
                for rule in diagnostics.RULES
                for i, (z, f) in enumerate([(1, 1), (3, 9)])
            ],
            columns=diversity_study.COLUMNS,
        )

    def test_mean_of_ratios_and_ratio_of_means(self) -> None:
        data = self.distances()
        _, _, a = self.draw("phoneme_diversity", data)
        _, note, b = self.draw("phoneme_diversity", data, "paper")
        np.testing.assert_allclose(a[a["estimand"]]["5"], 2 / 3)
        np.testing.assert_allclose(a["whiskers"]["5"], 1 / 3)
        np.testing.assert_allclose(b[b["estimand"]]["5"], 0.4)
        self.assertFalse(b["whiskers"])
        self.assertNotIn("线段", note)
        with self.assertRaises(ValueError):
            self.draw("phoneme_diversity", data.assign(m=10))

    def test_unscaled_distance_errors_are_never_default_ratio_errors(self) -> None:
        d = self.distances().assign(m=1000)
        _, _, default = self.draw("diversity", d)
        _, note, author = self.draw("diversity", d, "author-bars")
        _, _, absolute = self.draw("absolute_distance", d.drop(columns="fresh_dist"))
        self.assertFalse(default["whiskers"])
        self.assertIn("单位不同", note)
        np.testing.assert_allclose(author["whiskers"]["5"], 1)
        np.testing.assert_allclose(absolute["absolute"]["5"], 2)
        self.assertFalse(absolute["ratios"])
        with self.assertRaises(ValueError):
            self.draw("diversity", d, "paper")
        with self.assertRaises(ValueError):
            self.draw("absolute_distance", self.distances())

    def test_nearest_neighbor_excludes_row_not_value(self) -> None:
        self.assertEqual(diversity_study.neighbors(50), (5, 7, 1, 5, 15, 40))
        x = np.array([[0.0], [0.0], [1.0], [2.0]])
        rng = np.random.default_rng(9)
        ids = diversity_study.exact_candidates(
            x, np.arange(4), 1, cKDTree(x), rng, stable_ties=True
        )
        np.testing.assert_array_equal(ids, [1, 0, 0, 2])
        x = rng.normal(size=(91, 2))
        for k in (5, 65):
            ids = diversity_study.exact_candidates(x, np.arange(len(x)), k, cKDTree(x), rng)
            for i, j in enumerate(ids):
                nearest = np.argsort(np.linalg.norm(x - x[i], axis=1))[1 : k + 1]
                self.assertIn(j, nearest)

    def test_repeats_do_not_depend_on_worker_order(self) -> None:
        args = (173, 10, 0, 2)
        before = diversity_study.uniform_task(args)
        self.assertNotEqual(before, diversity_study.uniform_task((173, 10, 1, 2)))
        self.assertEqual(before, diversity_study.uniform_task(args))
        with self.assertRaises(ValueError):
            diversity_study.phoneme_trial(np.ones((19, 5)), 173, 10, 0)

    def test_multiple_disks_use_original_positions(self) -> None:
        points = np.array([[1.0, 0.0], [4.0, 0.0]])
        centers = np.array([[0.0, 0.0], [2.0, 0.0]])
        shifted, energies = mc_geometry.translate(points, centers, np.array([1.5, 1.25]))
        np.testing.assert_allclose(shifted, [[1.25, 0.0], [4.0, 0.0]])
        np.testing.assert_allclose(energies, [2, 1.5])
        with self.assertRaises(ValueError):
            mc_geometry.translate(points, points, np.ones(2))

    def test_decomposition_uses_equal_quotas(self) -> None:
        d = self.frame("mc_decomposition")
        fig, _, stats = self.draw("mc_decomposition", d)
        self.assertEqual(len(fig.axes), 6)
        self.assertEqual(stats["selected_per_large_class"], 12)
        self.assertEqual((stats["input"], stats["output"]), (70, 80))
        d.loc[d.selected == 0, "dy"] = 1
        with self.assertRaises(ValueError):
            self.draw("mc_decomposition", d)

    def test_confusion_metrics_have_distinct_denominators(self) -> None:
        stats = mc_noise.from_confusion(np.array([[3, 1, 0], [0, 2, 0], [0, 1, 1]]))
        self.assertAlmostEqual(stats["AvAcc"], 0.75)
        self.assertAlmostEqual(stats["CBA"], (0.75 + 0.5 + 0.5) / 3)
        self.assertAlmostEqual(stats["mGM"], 0.375 ** (1 / 3))
        self.assertAlmostEqual(stats["CEN"], np.log(7 * 6 * 6 * 3) / (16 * np.log(4)))
        self.assertEqual(mc_noise.from_confusion(np.eye(3))["CEN"], 0)
        self.assertEqual(mc_noise.from_confusion(np.ones((3, 3)) - np.eye(3))["mGM"], 0)
        for bad in (np.eye(2), np.eye(3) * 0.5, np.diag([1, 2, 0])):
            with self.assertRaises(ValueError):
                mc_noise.from_confusion(bad)

    def test_per_rate_and_preaveraged_noise_are_separate(self) -> None:
        d = self.frame("mc_affected")
        table = d.groupby(["method", "metric", "affected"], as_index=False).value.mean()
        table["noise_pct"] = "mean_5_25"
        _, _, raw = self.draw("mc_affected", d)
        _, _, given = self.draw("mc_affected", table)
        self.assertFalse(raw["aggregated_input"])
        self.assertTrue(given["aggregated_input"])
        self.assertEqual(raw["means"], given["means"])
        for bad in (pd.concat([d, table]), d.iloc[1:], d.assign(dataset="Other")):
            with self.assertRaises(ValueError):
                self.draw("mc_affected", bad)

    def test_noise_unit_classifier_and_counts(self) -> None:
        d = self.frame("mc_noise")
        for bad in (d.iloc[1:], d.assign(noise_pct=d.noise_pct / 100), d.assign(classifier="KNN")):
            with self.assertRaises(ValueError):
                self.draw("mc_noise", bad)
        for kind in ("mc_clean_counts", "mc_noisy_counts"):
            table = self.frame(kind)
            table.loc[0, "better"] += 1
            with self.assertRaises(ValueError):
                self.draw(kind, table)

    def test_train_only_and_crossed_designs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            for kind in (
                "simple_shapes",
                "rb_regions",
                "rb_spheres",
                "rb_methods",
                "mc_orbits",
                "mc_binary",
                "mc_decomposition",
                "mc_comparison",
            ):
                self.frame(kind).assign(split="test").to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "training"):
                    load_csv(path, kind, False)
            for kind in ("rb_radar", "mc_affected", "mc_clean_counts"):
                data = self.frame(kind)
                data.to_csv(path, index=False)
                self.assertEqual(len(load_csv(path, kind, False)), len(data))

    def test_source_importers_reject_changed_bytes_before_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            changed = root / "input.pdf"
            changed.write_bytes(b"changed")
            dest = root / "audit"
            for module in (prepare_climb, prepare_mcccr, prepare_simplicial):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    module.convert(changed, dest)
            for name in prepare_rbccr.DIGESTS:
                (root / name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_rbccr.convert(root, dest)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                simulate_diversity.observed(changed, 173)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
