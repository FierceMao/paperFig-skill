"""Independent checks of the estimands behind nine imbalance diagnostics."""

from __future__ import annotations

import json
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperfig.continual import memory_summary, pn_summary, scale_summary
from paperfig.diagnostic_examples import diagnostic_examples
from paperfig.rank_matrices import average_ranks, rank_rows
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from paperfig.subpopulation import improvement_summary, shift_statistics, stage_summary
from paperfig.zero_targets import target_gains


def _two_batches() -> pd.DataFrame:
    """Construct cosine vectors with the two first-row rankings in RankSim App. C.3."""
    rows = []
    for regime, models in [("balanced", ["Vanilla"]), ("imbalanced", ["Vanilla", "RankSim"])]:
        for batch, labels in enumerate(([1, 21, 25, 70], [5, 10, 40, 56])):
            features = [[1, 0], [1, 2], [-1, 0], [2, 1]]
            if batch:
                features[1], features[3] = features[3], features[1]
            for model in models:
                for j, target in enumerate(labels):
                    rows.append(
                        (regime, model, batch, f"{batch}-{j}", target, json.dumps(features[j]))
                    )
    return pd.DataFrame(rows, columns="regime model batch id target vector".split())


def _target_bins() -> pd.DataFrame:
    """Provide unequal test sizes and one deliberately untested target."""
    return pd.DataFrame(
        {
            "target": np.arange(8),
            "train_n": [0, 1, 19, 0, 20, 100, 101, 0],
            "test_n": [4, 1, 3, 2, 2, 0, 4, 1],
            "baseline_abs": [8, 1, 9, 8, 4, "", 12, 1],
            "proposed_abs": [4, 2, 3, 2, 2, "", 4, 2],
        }
    )


class DiagnosticTests(unittest.TestCase):
    """Guard the comparison units rather than matching rendered pixels."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build one reproducible input for each recipe."""
        plt.switch_backend("Agg")
        cls.data = {key: frame for key, (frame, _) in diagnostic_examples(173).items()}

    def tearDown(self) -> None:
        """Release all figures even if a comparison fails."""
        plt.close("all")

    def test_ranks_are_one_plus_strictly_greater(self) -> None:
        """A tie skips a position; it is not a dense rank or an average rank."""
        scores = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(rank_rows(scores), [[1, 1, 3], [1, 1, 3], [2, 2, 1]])
        for invalid in (np.ones((3, 4)), np.eye(2) * np.nan):
            with self.assertRaises(ValueError):
                rank_rows(invalid)

    def test_ranksim_appendix_two_batches(self) -> None:
        """Resolve the paper's first row after restoring sorted sample order."""
        summary = average_ranks(_two_batches().sample(frac=1, random_state=101))
        self.assertEqual(summary["batch_size"], 4)
        for block in summary["regimes"].values():
            self.assertEqual(block["batches"], 2)
            self.assertEqual(block["ranks"]["Label"][0], [1, 2, 3, 4])
            self.assertEqual(block["ranks"]["Vanilla"][0], [1, 2.5, 4, 2.5])
        self.assertEqual(summary["regimes"]["imbalanced"]["ranks"]["RankSim"][0], [1, 2.5, 4, 2.5])

    def test_invalid_vectors_and_unpaired_rows(self) -> None:
        """Do not silently discard a short batch or mismatch model outputs."""
        frame = _two_batches()
        with self.assertRaises(ValueError):
            average_ranks(frame.iloc[1:])
        for col, value in [
            ("target", 0),
            ("batch", 0),
            ("id", "new"),
            ("vector", "[0,0]"),
            ("vector", "[1,2,3]"),
            ("vector", "[1,NaN]"),
            ("vector", "[true,0]"),
        ]:
            broken = frame.copy()
            broken.at[16, col] = value
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                average_ranks(broken)

    def test_zero_target_boundaries(self) -> None:
        """Separate zero support inside and outside the observed target interval."""
        result = target_gains(_target_bins().iloc[::-1])
        self.assertEqual(
            result["region"], ["zero", "few", "few", "zero", "medium", "medium", "many", "zero"]
        )
        self.assertEqual(result["scope"][3], "interpolation")
        self.assertEqual(result["scope"][0], "extrapolation")
        self.assertEqual(result["scope"][-1], "extrapolation")
        self.assertEqual(result["missing_targets"], [5])
        self.assertEqual(result["gain"], [1, -1, 2, 3, 1, None, 2, -1])
        self.assertFalse(result["test_n_constant"])
        self.assertEqual(result["negative_bins"], 2)
        self.assertAlmostEqual(result["by_scope"]["extrapolation"]["gain"], 3 / 5)
        self.assertAlmostEqual(result["by_scope"]["observed"]["gain"], 15 / 10)
        self.assertAlmostEqual(result["by_scope"]["all"]["gain"], 24 / 17)

    def test_unsigned_losses_preserve_negative_values(self) -> None:
        """A loss increase must not wrap around to a large improvement."""
        frame = _target_bins()
        frame.loc[5, "test_n"] = 1
        for key in ("baseline_abs", "proposed_abs"):
            frame[key] = np.full(len(frame), 1 if key == "baseline_abs" else 2, dtype=np.uint64)
        result = target_gains(frame)
        self.assertEqual(result["negative_bins"], 8)
        self.assertAlmostEqual(result["by_scope"]["all"]["gain"], -8 / 18)

    def test_missing_targets_are_not_imputed(self) -> None:
        """Reserve blanks for untested bins and require an unbroken target grid."""
        for idx, key, value in [
            (5, "baseline_abs", 0),
            (1, "baseline_abs", ""),
            (1, "proposed_abs", -1),
            (3, "train_n", 0.5),
            (2, "target", 2.2),
        ]:
            frame = _target_bins().astype(object)
            frame.at[idx, key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                target_gains(frame)
        with self.assertRaises(ValueError):
            target_gains(_target_bins().assign(train_n=1))

    def test_two_zero_shot_figures_have_different_comparators(self) -> None:
        """The plotted sign is identical but the baselines are not interchangeable."""
        for key, expected in [
            ("dir_zero_gain", ("Vanilla", "LDS + FDS")),
            ("rank_zero_gain", ("LDS + FDS", "RankSim")),
        ]:
            fig, caption, result = SOURCE_PLOTS[key](_target_bins(), key, "", resolve(key))
            self.assertEqual((result["baseline"], result["proposed"]), expected)
            self.assertIn("叉号", caption)
            self.assertEqual(len(fig.axes[1].containers[0].patches), 7)
            self.assertLess(fig.axes[1].get_ylim()[0], -1)

    def test_unseen_pairs_and_entropy_directions(self) -> None:
        """Two equally frequent labels can still have perfect association."""
        frame = pd.DataFrame(
            [("A", "a", 0, 10, 1), ("A", "a", 1, 0, 1), ("A", "b", 0, 0, 0), ("A", "b", 1, 10, 1)],
            columns="dataset attribute label train_n test_n".split(),
        )
        result = shift_statistics(frame)["A"]
        self.assertEqual(result, {"SC": 1, "AI": 1, "CI": 1, "AG": 1, "unseen_cells": 1})
        self.assertEqual(shift_statistics(frame.assign(train_n=4))["A"]["SC"], 0)
        self.assertEqual(shift_statistics(frame.assign(train_n=4))["A"]["AG"], 0)
        key = "shift_profile"
        fig, _, _ = SOURCE_PLOTS[key](frame, key, "", resolve(key))
        self.assertEqual([ax.xaxis_inverted() for ax in fig.axes], [False, True, True, False])
        with self.assertRaises(ValueError):
            shift_statistics(frame.iloc[1:])
        with self.assertRaises(ValueError):
            shift_statistics(frame.assign(unseen="0"))

    def test_unknown_attributes_are_not_zero(self) -> None:
        """Distinguish unavailable attributes and an observed one-level attribute."""
        frame = pd.DataFrame(
            [
                ("A", "NA", 0, 1, 1, 1.0),
                ("A", "NA", 1, 3, 1, 1.0),
                ("B", "a", 0, 1, 1, np.nan),
                ("B", "a", 1, 1, 1, np.nan),
            ],
            columns="dataset attribute label train_n test_n unseen".split(),
        )
        result = shift_statistics(frame)
        self.assertIsNone(result["A"]["SC"])
        self.assertIsNone(result["A"]["AI"])
        self.assertIsNone(result["A"]["unseen_cells"])
        self.assertEqual(result["A"]["AG"], 1)
        self.assertAlmostEqual(result["A"]["CI"], 0.8112781244591328)
        self.assertIsNone(result["B"]["AI"])
        self.assertEqual(result["B"]["SC"], 0)
        self.assertEqual(result["B"]["AG"], 0)
        with self.assertRaises(ValueError):
            shift_statistics(frame.drop(columns="unseen"))

    def test_gain_keeps_both_uncertainties_and_negative_tail(self) -> None:
        """Preserve the CivilComments contrast from Yang et al., Table 3."""
        frame = self.data["worst_gain"].copy()
        frame["error_type"] = "reported"
        frame.loc[frame.dataset == "AG-1", "measure"] = "accuracy"
        frame.loc[frame.dataset == "CI-1", "measure"] = "min_attr_auroc"
        for name, score, error in [("ERM", 63.2, 1.2), ("JTT", 51, 4.2)]:
            mask = (frame.dataset == "AI-1") & (frame.method == name)
            frame.loc[mask, ["score_pct", "error_pp"]] = [score, error]
        key = "worst_gain"
        fig, caption, result = SOURCE_PLOTS[key](frame, key, "", resolve(key))
        block = result["datasets"]["AI-1"]
        j = result["methods"].index("JTT")
        self.assertAlmostEqual(block["gain_pp"][j], -12.2)
        self.assertAlmostEqual(block["method_error"][j], 4.2)
        self.assertAlmostEqual(block["erm_error"], 1.2)
        self.assertIn(["AI-1", "JTT"], result["outside_source_axis"])
        self.assertLess(fig.axes[0].get_ylim()[0], -16.4)
        self.assertIn("类型未确认", caption)
        self.assertIn("最差属性组 AUROC", caption)
        self.assertIn("总体准确率", caption)

    def test_gain_rejects_mixed_estimands(self) -> None:
        """Differences must use one metric per dataset and one uncertainty type."""
        frame = self.data["worst_gain"]
        for field, value in [
            ("measure", "accuracy"),
            ("error_type", "se"),
            ("error_pp", -1),
            ("shift", "AG"),
            ("score_pct", 101),
        ]:
            broken = frame.copy()
            broken.at[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                improvement_summary(broken)
        with self.assertRaises(ValueError):
            improvement_summary(frame[frame.method != "ERM"])
        with self.assertRaises(ValueError):
            improvement_summary(frame.iloc[:-1])

    def test_two_stage_axes_and_equal_dataset_weights(self) -> None:
        """Asymmetric values detect swapped rows and columns and omitted cells."""
        frame = self.data["stage_balance"].copy()
        frame["wga_pct"] = 50
        frame.loc[
            (frame.dataset == "SC-1")
            & (frame.representation == "uniform")
            & (frame.classifier_rule == "sampling"),
            "wga_pct",
        ] = 70
        matrix = stage_summary(frame)["SC"]["mean_wga_pct"]
        self.assertEqual(matrix, [[50, 60, 50], [50, 50, 50], [50, 50, 50]])
        with self.assertRaises(ValueError):
            stage_summary(frame.iloc[1:])

    def test_published_panel_means_never_become_pseudo_datasets(self) -> None:
        """Only explicitly declared published means may bypass dataset aggregation."""
        key = "stage_balance"
        frame = self.data[key]
        cols = ["shift", "representation", "classifier_rule"]
        published = (
            frame.groupby(cols, as_index=False).wga_pct.mean().assign(scope="published_mean")
        )
        _, caption, stats = SOURCE_PLOTS[key](published, key, "", resolve(key))
        self.assertIn("已发表", caption)
        for code, original in stage_summary(frame).items():
            self.assertIsNone(stats[code]["datasets"])
            self.assertEqual(stats[code]["mean_wga_pct"], original["mean_wga_pct"])
        for broken in (
            published.iloc[1:],
            published.drop(columns="scope"),
            published.assign(dataset="fake"),
            pd.concat([published, published.iloc[:1]]),
            published.assign(scope="unknown"),
        ):
            with self.assertRaises(ValueError):
                stage_summary(broken)

    def test_memory_averages_over_tasks_not_classes(self) -> None:
        """The first fifty classes occupy one of eleven checkpoints."""
        frame = self.data["exemplar_sweep"].copy()
        frame["accuracy_pct"] = np.where(frame.seen == 50, 88, 0)
        result = memory_summary(frame)
        for panel in result["panels"].values():
            for pair in panel.values():
                self.assertEqual(pair, {"base": [8] * 3, "plus": [8] * 3})
        for partial in [frame.iloc[1:], frame[frame.seen != 50], frame[frame.variant != "plus"]]:
            with self.assertRaises(ValueError):
                memory_summary(partial)

    def test_scalars_keep_real_arrival_order(self) -> None:
        """Do not sort the bars by value or use one common task partition."""
        frame = self.data["lws_weights"].copy()
        frame["scale"] = (101 - frame["index"]) / 100
        result = scale_summary(frame.sample(frac=1, random_state=15))
        self.assertEqual(result["Ordered"]["scale"][:2], [1, 0.99])
        self.assertEqual(result["Ordered"]["task"][59:61], [2, 3])
        self.assertEqual(result["Conventional"]["task"][59:61], [2, 2])
        for key, value in [("index", 2), ("introduced", 2), ("class", "absent")]:
            broken = frame.copy()
            broken.at[0, key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                scale_summary(broken)

    def test_pn_is_a_signed_ratio_of_cohort_means(self) -> None:
        """Unequal negative gradients make a mean of ratios detectably wrong."""
        frame = self.data["task_gradients"].copy()
        mask = (frame.dataset == "CIFAR100") & (frame.task == 1)
        frame.loc[mask, "pos_mean"] = 0.04
        frame.loc[mask, "neg_mean"] = [-0.01, -0.03] * 5
        frame.loc[mask, "correct"] = [30, 50] * 5
        result = pn_summary(frame)
        self.assertAlmostEqual(result["CIFAR100"]["1"]["pn"][0], -2)
        self.assertAlmostEqual(result["CIFAR100"]["1"]["accuracy_pct"][0], 40)
        self.assertEqual(result["TinyImageNet"]["14"]["tasks"], list(range(14, 21)))
        self.assertNotIn("accuracy_pct", result["TinyImageNet"]["14"])

    def test_pn_rejects_missing_classes_signs_and_empty_denominators(self) -> None:
        """Check every cohort from the stage of introduction onward."""
        frame = self.data["task_gradients"]
        for field, value in [
            ("pos_mean", -0.1),
            ("neg_mean", 0.2),
            ("correct", 101),
            ("total", 99),
            ("origin", 2),
        ]:
            broken = frame.copy()
            broken.at[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pn_summary(broken)
        for invalid in (frame.iloc[:-1], frame.assign(neg_mean=0)):
            with self.assertRaises(ValueError):
                pn_summary(invalid)

    def test_restylings_preserve_all_nine_summaries(self) -> None:
        """Changing to monochrome and a slide layout cannot change a comparison."""
        self.assertEqual(len(self.data), 9)
        for key, frame in self.data.items():
            with self.subTest(key=key):
                original = frame.copy()
                chart = SOURCE_PLOTS[key]
                fig, _, baseline = chart(frame, key, "", resolve(key))
                plt.close(fig)
                fig, _, styled = chart(frame, key, "", resolve(key, theme="talk", palette="mono"))
                plt.close(fig)
                self.assertEqual(baseline, styled)
                pd.testing.assert_frame_equal(original, frame)


if __name__ == "__main__":
    unittest.main()
