"""Independent finite examples for operating ranges and conditional resampling."""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperfig.cost_envelopes import hull_summary, sampling_summary
from paperfig.cost_examples import cost_examples
from paperfig.cost_intervals import binomial_summary, paired_summary
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve


class CostCurveTests(unittest.TestCase):
    """Check both geometrical equivalence and which observations are paired."""

    @classmethod
    def setUpClass(cls) -> None:
        """Construct a common set of inputs for the four paper figures."""
        plt.switch_backend("Agg")
        cls.example = {key: data for key, (data, _) in cost_examples(173).items()}

    def tearDown(self) -> None:
        """Release figures even after a failed assertion."""
        plt.close("all")

    def test_exact_breaks_with_dominated_and_coincident_points(self) -> None:
        """A decision with FPR=.2 and FNR=.3 beats the constants on (2/9,8/11)."""
        frame = pd.DataFrame(
            [("A", 7, 3, 2, 8), ("B", 6, 4, 3, 7), ("C", 7, 3, 2, 8)],
            columns="candidate tp fn fp tn".split(),
        )
        result = hull_summary(frame)
        self.assertEqual(len(result["rates"]), 3)
        self.assertEqual(len(result["lines"]), 4)
        self.assertEqual(result["added_constants"], 2)
        self.assertEqual(result["hull"], [[0, 0], [0.2, 0.7], [1, 1]])
        self.assertEqual(result["operating_range_open"], [2 / 9, 8 / 11])
        self.assertEqual(result["envelope"]["x"], [0, 2 / 9, 8 / 11, 1])
        self.assertEqual(result["envelope"]["cost"], [0, 2 / 9, 3 / 11, 0])
        self.assertEqual(hull_summary(frame.iloc[::-1]), result)

    def test_empty_advantage_and_perfect_classifier(self) -> None:
        """Do not claim a useful interval when all decisions lie below the diagonal."""
        frame = pd.DataFrame(
            [("A", 1, 3, 3, 1), ("B", 2, 2, 2, 2)], columns="candidate tp fn fp tn".split()
        )
        poor = hull_summary(frame)
        self.assertEqual(poor["operating_range_open"], [])
        self.assertEqual(poor["envelope"]["cost"], [0, 0.5, 0])
        frame.loc[0] = ("A", 4, 0, 0, 4)
        perfect = hull_summary(frame)
        self.assertEqual(perfect["hull"], [[0, 0], [0, 1], [1, 1]])
        self.assertEqual(perfect["operating_range_open"], [0, 1])
        self.assertEqual(perfect["envelope"]["cost"], [0, 0])

    def test_direct_minimum_matches_every_envelope_segment(self) -> None:
        """Compare against pointwise minimization without using hull geometry."""
        rng = np.random.default_rng(201)
        for _ in range(20):
            fp, fn = rng.integers(0, 11, size=(2, 50))
            frame = pd.DataFrame(
                {"candidate": np.arange(50), "fp": fp, "fn": fn, "tn": 10 - fp, "tp": 10 - fn}
            )
            curve = hull_summary(frame)["envelope"]
            x = np.unique(np.r_[np.linspace(0, 1, 2001), curve["x"]])
            direct = np.minimum(x, 1 - x)
            for a, b in zip(fp, fn):
                direct = np.minimum(direct, (a * (1 - x) + b * x) / 10)
            np.testing.assert_allclose(np.interp(x, curve["x"], curve["cost"]), direct, atol=2e-15)

    def test_narrow_interval_is_not_lost_to_display_resolution(self) -> None:
        """Retain a classifier useful only in an interval narrower than one pixel."""
        frame = pd.DataFrame(
            [["M", 500001, 499999, 499999, 500001], ["X", 0, 1000000, 1000000, 0]],
            columns="candidate tp fn fp tn".split(),
        )
        self.assertEqual(hull_summary(frame)["operating_range_open"], [0.499999, 0.500001])

    def test_prior_mass_is_not_raw_training_ratio(self) -> None:
        """The paper's FP:FN arrows descend from 10 to 1 as PC increases."""
        frame = self.example["sampling_cost"].assign(prior=0.5337)
        stats = sampling_summary(frame)
        np.testing.assert_allclose(stats["pc"], [5337 / (5337 + 4663 * r) for r in [10, 5, 2, 1]])
        self.assertEqual(stats["panels"], sampling_summary(frame.assign(prior=0.5337))["panels"])
        over = stats["panels"]["over"]
        self.assertGreater(min(over["envelope"]["cost"]), 0)
        self.assertEqual(over["beats_constants"], [False, False, True, True])
        self.assertEqual(
            over["envelope"],
            sampling_summary(frame.assign(ratio=frame.ratio * 3))["panels"]["over"]["envelope"],
        )
        self.assertNotEqual(stats["pc"], sampling_summary(frame.assign(prior=0.1))["pc"])

    def test_reject_counts_and_decision_mismatches(self) -> None:
        """Guard sample totals, ratio identifiers, label errors and invalid counts."""
        d = self.example["sampling_cost"]
        for frame in (
            d.assign(tn=-1),
            d.assign(fn=0.1),
            d.assign(fn=0, tp=0),
            d.assign(prior=1),
            d.assign(ratio=0),
            d.assign(ratio=1),
            d.assign(sampling="under"),
            d.assign(fp=d.fp + (d.index == 0)),
            d.assign(prior=np.linspace(0.3, 0.7, len(d))),
        ):
            with self.assertRaises(ValueError):
                sampling_summary(frame)

    def test_published_matrix_and_exact_order_statistics(self) -> None:
        """Figure 16(a): 20 true positives in the sample, 10 true negatives."""
        data = pd.DataFrame([[16, 4, 4, 6, 100]], columns="tp fn fp tn draws".split())
        stats = binomial_summary(data)
        self.assertEqual(stats["test_positive_fraction"], 2 / 3)
        self.assertEqual(stats["rates"], [0.4, 0.2])
        self.assertEqual(stats["rank_per_tail"], 5)
        lines = np.repeat(stats["resampled_endpoints"], stats["multiplicity"], axis=0)
        self.assertEqual(lines.shape, (100, 2))
        np.testing.assert_allclose(lines * [10, 20], np.rint(lines * [10, 20]))
        for i, x in enumerate(stats["pc"]):
            costs = np.sort((1 - x) * lines[:, 0] + x * lines[:, 1])
            self.assertAlmostEqual(stats["lower"][i], costs[4])
            self.assertAlmostEqual(stats["upper"][i], costs[-5])
        self.assertEqual(binomial_summary(data.assign(draws=500))["rank_per_tail"], 25)

    def test_degenerate_bootstrap_and_invalid_replicates(self) -> None:
        """A perfect observed classifier has a degenerate conditional bootstrap."""
        d = self.example["cost_interval"]
        stats = binomial_summary(d.assign(fp=0, fn=0))
        self.assertEqual(stats["multiplicity"], [100])
        self.assertEqual(set(stats["lower"] + stats["upper"]), {0.0})
        for draws in (0, 99, 120, 501, 20001, 1000.5):
            with self.assertRaises(ValueError):
                binomial_summary(d.assign(draws=draws))
        with self.assertRaises(ValueError):
            binomial_summary(pd.concat([d, d]))

    def test_identical_margins_are_not_identical_pairs(self) -> None:
        """Holding both confusion matrices fixed must not erase error correlation."""
        d = self.example["cost_difference"]
        result = paired_summary(d)
        shared, disjoint = result["panels"].values()
        self.assertEqual(shared["first"], disjoint["first"])
        self.assertEqual(shared["second"], disjoint["second"])
        self.assertEqual(shared["difference"], disjoint["difference"])
        self.assertEqual(shared["joint_errors"], [[12, 2, 0, 6], [32, 6, 0, 2]])
        self.assertEqual(disjoint["joint_errors"], [[6, 8, 6, 0], [30, 8, 2, 0]])
        np.testing.assert_allclose(shared["difference"], [-0.1, -0.15])
        self.assertLess(shared["upper"][100], 0)
        self.assertGreater(disjoint["upper"][100], 0)
        self.assertEqual(result, paired_summary(d.sample(frac=1, random_state=34)))
        for panel in paired_summary(d.assign(first=d.second))["panels"].values():
            self.assertEqual(set(panel["lower"] + panel["upper"]), {0.0})

    def test_strict_test_identity_and_binary_predictions(self) -> None:
        """Marginal metrics or unpaired rows cannot replace joint predictions."""
        d = self.example["cost_difference"]
        changed = d.copy()
        changed.loc[0, "truth"] = 1 - changed.loc[0, "truth"]
        for frame in (
            changed,
            d.assign(first=0.5),
            d.assign(truth=1),
            d.iloc[:-1],
            d.drop(columns="id"),
            d.assign(id="same"),
        ):
            with self.assertRaises(ValueError):
                paired_summary(frame)
        single = paired_summary(d[d.scenario == "Shared errors"])
        self.assertEqual(len(single["panels"]), 1)

    def test_restyle_preserves_statistics_and_extreme_positions(self) -> None:
        """Make sure style selection, dense marks and interval drawing are separate."""
        for key, d in self.example.items():
            with self.subTest(kind=key):
                if key == "sampling_cost":
                    d = d.assign(prior=0.001)
                fig, _, a = SOURCE_PLOTS[key](d, key, "", resolve(key))
                fig.canvas.draw()
                _, _, b = SOURCE_PLOTS[key](d, key, "", resolve(key, palette="mono"))
                self.assertEqual(a, b)
                if key == "sampling_cost":
                    for ax in fig.axes:
                        self.assertEqual([t.xy[0] for t in ax.texts], a["pc"])
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
