"""Independent small-design checks for neighborhood and budget figures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gallery
from paperfig.data import load_csv
from paperfig.neighborhood import (
    COMBINED,
    TYPES,
    fold_means,
    minority_types,
    plot_association,
    plot_nb_outcomes,
    plot_neighborhoods,
    rank_fit,
)
from paperfig.sampling_budget import prior_summary, rbu_summary
from paperfig.sampling_examples import budget_examples
from paperfig.style import resolve


class SamplingTests(unittest.TestCase):
    """Test input roles, numerical invariants, rejection and plot provenance."""

    @classmethod
    def setUpClass(cls) -> None:
        """Share one set of synthetic training and outer-test logs."""
        plt.switch_backend("Agg")
        cls.data = {k: v[0] for k, v in budget_examples(gallery.SEED).items()}

    def tearDown(self) -> None:
        """Close all axes, including those constructed before validation failed."""
        plt.close("all")

    def test_five_neighbors_exact_category_boundaries(self) -> None:
        """All six possible counts have explicit and distinct interval semantics."""
        self.assertEqual(
            minority_types(np.arange(6)).tolist(),
            ["outlier", "rare", "borderline", "borderline", "safe", "safe"],
        )
        for val in (-1, 2.1, np.nan, 6):
            with self.subTest(val=val), self.assertRaises(ValueError):
                minority_types(np.array([val]))

    def test_projected_positions_do_not_recompute_neighbors(self) -> None:
        """Use a totally collapsed projection with different original neighborhoods."""
        data = self.data["minority_types"].assign(space="projected", x=0.0, y=0.0)
        positive = data.role == "minority"
        data.loc[positive, "same5"] = data[positive].panel.map(dict(zip(TYPES, [5, 2, 1, 0])))
        kind = "minority_types"
        _, _, profiles = plot_neighborhoods(data, kind, "", resolve(kind))
        for key in TYPES:
            self.assertEqual(profiles[key]["percent"][key], 100.0)
        with self.assertRaisesRegex(ValueError, "Missing column"):
            plot_neighborhoods(data.drop(columns="same5"), kind, "", resolve(kind))
        with self.assertRaisesRegex(ValueError, "omit same5"):
            plot_neighborhoods(data.assign(space="xy"), kind, "", resolve(kind))
        data.loc[positive, "same5"] = 6
        with self.assertRaisesRegex(ValueError, "Impossible"):
            plot_neighborhoods(data, kind, "", resolve(kind))

    def test_neighbor_profiles_reject_a_test_split(self) -> None:
        """An aligned-looking visualization is no reason to learn from test points."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            self.data["minority_types"].assign(split="test").to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "training"):
                load_csv(path, "minority_types", False)

    def test_visual_examples_differ_by_neighborhood_not_imbalance(self) -> None:
        """Each scenario has 580:60 observations and the intended main category."""
        kind = "minority_types"
        frame = self.data[kind].drop(columns="same5")
        _, _, profiles = plot_neighborhoods(frame, kind, "", resolve(kind))
        for name in TYPES:
            stats = profiles[name]
            self.assertEqual((stats["majority"], stats["minority"]), (580, 60))
            self.assertEqual(len(stats["same5"]), 60)
            self.assertGreater(stats["percent"][name], 50)
        relabeled = frame.assign(panel=frame.panel.replace({"outlier": "safe", "safe": "outlier"}))
        with self.assertRaisesRegex(ValueError, "highest"):
            plot_neighborhoods(relabeled, kind, "", resolve(kind))

    def test_paired_rounding_precedes_decisions(self) -> None:
        """A small nonzero difference can be a tie in the published score table."""
        rows = [
            (ds, "NB", m, f, metric, 0.700042 if m == "C" else 0.700041 + diff)
            for ds, diff in (("d1", 0), ("d2", 0.002), ("d3", -0.04))
            for metric in COMBINED
            for m in ("C", "D")
            for f in range(10)
        ]
        data = pd.DataFrame(rows, columns="dataset classifier method fold metric value".split())
        table = fold_means(data, "C")
        self.assertEqual(table.loc[("d1", "NB", "AUC")].to_list(), [0.7, 0.7])
        kind = "nb_outcomes"
        _, _, report = plot_nb_outcomes(data, kind, "C", resolve(kind))
        self.assertEqual(report["metrics"]["AUC"]["D"], [1, 1, 1])
        for bad in (data.iloc[1:], pd.concat([data, data.iloc[:1]]), data[data.fold != 9]):
            with self.assertRaises(ValueError):
                fold_means(bad, "C")
        with self.assertRaisesRegex(ValueError, "reference"):
            fold_means(data, "absent")

    def test_regression_uses_observed_support_and_pair_resampling(self) -> None:
        """An exact decreasing line has fixed slope, endpoint predictions and rho."""
        x = np.arange(10.0, 90.0, 10.0)
        y = 9 - x / 10
        info = rank_fit(x, y)
        self.assertAlmostEqual(info["correlation"], -1)
        self.assertAlmostEqual(info["intercept"], 9)
        self.assertAlmostEqual(info["slope"], -0.1)
        self.assertEqual((min(info["grid"]), max(info["grid"])), (10, 80))
        np.testing.assert_allclose(info["lower"], info["upper"], atol=1e-12)
        self.assertIsNone(rank_fit(x, np.ones(x.size))["correlation"])
        with self.assertRaisesRegex(ValueError, "three"):
            rank_fit(x[:2], y[:2])

    def test_context_and_percentage_must_not_shift_between_methods(self) -> None:
        """Profiles must describe one population and must sum to about 100."""
        kind = "type_ranks"
        frame = self.data[kind].copy()
        frame.loc[0, "scope"] = "published"
        with self.assertRaisesRegex(ValueError, "scope"):
            plot_association(frame, kind, "RBU", resolve(kind))
        frame.loc[0, "scope"] = "train"
        frame.loc[0, "safe"] += 0.1
        with self.assertRaisesRegex(ValueError, "varies"):
            plot_association(frame, kind, "RBU", resolve(kind))
        with self.assertRaisesRegex(ValueError, "percentages"):
            plot_association(frame.assign(safe=100), kind, "RBU", resolve(kind))

    def test_nested_sweep_cannot_pool_folds_as_datasets(self) -> None:
        """Constant within-dataset effects yield a known mean and bootstrap limits."""
        d = self.data["rbu_sweep"]
        d = d[d.dataset.isin(["P00", "P01"])].copy()
        d["value"] = np.where(d.dataset == "P00", 0.1, 0.7) + 0.01 * d.fold
        a = rbu_summary(d.sample(frac=1, random_state=50))
        for sweep in ("gamma", "ratio"):
            report = a["panels"][sweep]["G-mean"]["NB"]
            np.testing.assert_allclose(report["mean"], 0.445)
            np.testing.assert_allclose(report["lower"], 0.145)
            np.testing.assert_allclose(report["upper"], 0.745)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rbu_summary(d.iloc[1:])
        with self.assertRaisesRegex(ValueError, "grid"):
            rbu_summary(d[d.setting != 0.001])
        with self.assertRaisesRegex(ValueError, "Pair"):
            rbu_summary(d[~((d.sweep == "ratio") & (d.dataset == "P01"))])

    def test_omitted_display_columns_survive_and_tied_maxima_are_reported(self) -> None:
        """Keep every appendix cell even when a particular axis stops early."""
        data = self.data["budget_prior"].copy()
        data.loc[(data.budget == "1") & (data.minority_pct.isin([80, 90])), "auc"] = 0.98
        summary = prior_summary(data)
        self.assertEqual(summary["curves"]["1"]["max_auc_at"], [80, 90])
        self.assertEqual(summary["error_omitted_pct"], [90, 95])
        self.assertEqual(len(summary["curves"]["1"]["error_pct"]), 13)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            prior_summary(data.iloc[1:])
        with self.assertRaisesRegex(ValueError, "natural"):
            prior_summary(data.assign(natural_pct=0.239))
        with self.assertRaisesRegex(ValueError, "auc"):
            prior_summary(data.assign(auc=82))

    def test_paper_and_fallback_filters_skip_distant_fixture_sets(self) -> None:
        """Building a small gallery should not construct 130,000 held-out label scores."""
        with (
            patch.object(gallery, "longitudinal_examples", side_effect=AssertionError("unrelated")),
            patch.object(gallery, "budget_examples", side_effect=AssertionError("unrelated")),
        ):
            small = gallery.examples({"pblo_density", "pr"})
        self.assertEqual(set(small), {"pblo_density", "pr"})
        isolated = gallery.examples({"rbu_sweep", "budget_prior"})
        for name, (data, _) in isolated.items():
            self.assertEqual(data.to_csv(index=False), self.data[name].to_csv(index=False))


if __name__ == "__main__":
    unittest.main()
