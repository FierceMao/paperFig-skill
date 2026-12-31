"""Paired budget, vector extraction and allocation checks for FairFAL."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from paperfig.data import load_csv
from paperfig.fal_compare import compare_curves
from paperfig.fal_examples import fal_examples
from paperfig.fal_panels import client_grid
from paperfig.fal_statistics import acquisition_curves, paired_gain, selector_curves
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from prepare_fairfal import class_totals, path_segments


class FairFALTests(unittest.TestCase):
    """Use exact small-sample arithmetic and reject silently changed estimands."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = {k: v[0] for k, v in fal_examples(173).items()}

    def tearDown(self) -> None:
        plt.close("all")

    def test_signed_rank_exact_including_zero_and_tie(self) -> None:
        delta = np.array([0.0, 1.0, 2.0, -2.0, 4.0, -5.0])
        ref = delta[delta != 0]
        ranks = rankdata(abs(ref))
        observed = ranks[ref > 0].sum()
        sums = np.array(list(product([0, 1], repeat=len(ref)))) @ ranks
        out = paired_gain(delta)
        self.assertEqual(out["p_local_greater"], float(np.mean(sums >= observed)))
        self.assertEqual(out["p_global_greater"], float(np.mean(sums <= observed)))
        self.assertEqual(out["positive_fraction"], 0.5)
        self.assertEqual(out["nonzero"], 5)
        self.assertEqual(paired_gain(np.zeros(5))["p_two_sided"], 1)

    def test_five_pairs_and_hodges_lehmann(self) -> None:
        out = paired_gain(np.array([1.0, 1.0, 1.0, 2.0, 15.0]))
        self.assertAlmostEqual(out["hodges_lehmann"], 1.5)
        self.assertAlmostEqual(out["p_local_greater"], 1 / 32)
        self.assertAlmostEqual(out["p_two_sided"], 1 / 16)

    def test_paired_trapezoids_on_uneven_budgets(self) -> None:
        d = self.data["fal_selectors"].copy()
        d = d[d.fraction.isin([0.05, 0.10, 0.45])].copy()
        d["accuracy"] = 0.4
        d.loc[(d.selector == "L") & (d.fraction == 0.45), "accuracy"] = 0.6
        _, _, report = selector_curves(d.sample(frac=1, random_state=2))
        self.assertEqual(len(report["pairs"]), 8)
        for part in report["pairs"]:
            self.assertAlmostEqual(part["mean_local_minus_global"], 350)
            self.assertAlmostEqual(part["final_delta_pp"], 20)
            self.assertAlmostEqual(part["p_holm_two_sided"], 0.5)

    def test_digitized_mean_has_no_paired_inference(self) -> None:
        d = self.data["fal_selectors"].copy()
        d = d[d.seed == 1].assign(seed="digitized")
        d = d.assign(low=d.accuracy - 0.01, high=d.accuracy + 0.01)
        _, _, report = selector_curves(d)
        self.assertEqual(report["band"], "digitized")
        self.assertIsNone(report["observed_seeds"])
        self.assertNotIn("p_local_greater", report["pairs"][0])
        for bad in [d.drop(columns="low"), d.assign(seed="mean"), d.assign(low=0.99)]:
            with self.assertRaises(ValueError):
                selector_curves(bad)

    def test_missing_seed_or_selector(self) -> None:
        d = self.data["fal_selectors"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            selector_curves(d.iloc[1:])
        with self.assertRaisesRegex(ValueError, "G and L"):
            selector_curves(d[d.selector == "G"])
        with self.assertRaisesRegex(ValueError, "pool"):
            selector_curves(
                d.assign(seed=np.where(d.seed == 1, "digitized", "S2-" + d.seed.astype(str)))
            )

    def test_accumulate_before_dividing_and_averaging(self) -> None:
        d = self.data["fal_groups"]
        d = d[(d.seed <= 2) & (d.cycle <= 2)].copy()
        # One run adds 1 then 9, the other adds 1 then 3.
        d["value"] = 0
        d.loc[(d.cycle == 1) & (d.group == "Minority"), "value"] = 1
        for seed, count in [(1, 9), (2, 3)]:
            d.loc[(d.group == "Majority") & (d.cycle == 2) & (d.seed == seed), "value"] = count
        profile, _, _ = acquisition_curves(d)
        values = profile[(profile.cycle == 2) & (profile.group == "Minority")].share
        np.testing.assert_allclose(values, (1 / 10 + 1 / 4) / 2)
        d.loc[d.index[-1], "value"] += 1
        with self.assertRaisesRegex(ValueError, "equal cumulative"):
            acquisition_curves(d)

    def test_shares_are_not_accumulated_twice(self) -> None:
        d = self.data["fal_groups"]
        d = d[d.seed == 1].assign(seed="mean", basis="cumulative_share", value=1 / 3)
        avg, _, _ = acquisition_curves(d)
        np.testing.assert_allclose(avg.share, 1 / 3)
        d.loc[d.index[0], "value"] = 0.0
        with self.assertRaisesRegex(ValueError, "sum to one"):
            acquisition_curves(d)

    def test_client_grid_zero_is_not_missing(self) -> None:
        d = self.data["fal_clients"].copy()
        self.assertTrue((d["count"] == 0).any())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            client_grid(d.drop(d.index[d["count"] == 0][0]))
        d.loc[d.index[0], "count"] += 1
        with self.assertRaisesRegex(ValueError, "preserve"):
            client_grid(d)

    def test_paired_and_shared_references_cannot_be_mixed(self) -> None:
        d = self.data["fal_benchmark"]
        for bad in [
            d[~((d.method == "Coreset") & (d.selector == "L"))],
            d[~((d.method == "Ours") & (d.dataset == "Set B"))],
            d[~((d.method == "Entropy") & (d.seed == 1))],
        ]:
            with self.assertRaises(ValueError):
                compare_curves(bad, "fal_benchmark")
        _, info, _, _ = compare_curves(d, "fal_benchmark")
        self.assertEqual(len(info["shared"]), 5)
        self.assertEqual(info["observed_seeds"], 5)

    def test_seed_guard_is_specific_to_active_learning(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.csv"
            self.data["fal_selectors"].to_csv(path, index=False)
            load_csv(path, "fal_selectors", False)
            with self.assertRaisesRegex(ValueError, "seed"):
                load_csv(path, "client_counts", False)
            self.data["fal_clients"].assign(split="test").to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "training"):
                load_csv(path, "fal_clients", False)

    def test_vector_subpaths_and_long_tail_truncation(self) -> None:
        parts = list(path_segments(["q", "1 4 m", "2 3 l", "5 8 m", "9 3 l", "h"]))
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[1][0], 3)
        self.assertEqual(int(class_totals(20).sum()), 17023)
        self.assertEqual(int(class_totals(1).sum()), 50000)

    def test_monochrome_and_source_share_statistics(self) -> None:
        for name, frame in self.data.items():
            with self.subTest(recipe=name):
                stats = []
                for palette in ("source", "mono"):
                    look = resolve(name, palette=palette)
                    with plt.rc_context(look.rc()):
                        fig, caption, report = SOURCE_PLOTS[name](frame, name, "", look)
                        fig.canvas.draw()
                        self.assertTrue(caption)
                        stats.append(json.dumps(report, allow_nan=False))
                        plt.close(fig)
                self.assertEqual(stats[0], stats[1])
