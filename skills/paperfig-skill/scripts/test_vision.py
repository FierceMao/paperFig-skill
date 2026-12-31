"""Regression checks for vision imbalance definitions and source-specific experiments."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from paperfig.acsl import ap_windows
from paperfig.detector_profiles import detector_profile
from paperfig.lvis_eval import cap_summary
from paperfig.lvis_growth import checkpoints, frequency_bins, growth_summary
from paperfig.lvis_inventory import agreement, class_lists, image_histogram, size_histogram
from paperfig.lvis_simulation import gaussian_ap, subset_ap_summary
from paperfig.object_centers import BINS, center_maps
from paperfig.segmentation_profiles import dice_design, pixel_distribution
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from paperfig.vision_examples import vision_specific_examples
from prepare_acsl import box_totals


class VisionTests(unittest.TestCase):
    """Check independent counts, missing values and study-specific denominators."""

    @classmethod
    def setUpClass(cls) -> None:
        """Share read-only simulated inputs across tests."""
        plt.switch_backend("Agg")
        cls.data = {k: value[0] for k, value in vision_specific_examples(173).items()}

    def tearDown(self) -> None:
        """Do not retain any rendered figures."""
        plt.close("all")

    def test_distinct_categories_and_empty_images(self) -> None:
        """Instance repetition must not increase image-level category count."""
        d = pd.DataFrame({"image": [1, 2, 3], "classes": ['[4,"4",7]', "[]", "[8]"]})
        hist = image_histogram(d.assign(dataset="V"))["V"]
        self.assertEqual(hist["empty"], 1)
        self.assertEqual(hist["mean"], 1)
        self.assertEqual(hist["counts"], [1, 1, 1])
        for invalid in ("[true]", "null", '[" "]', "{}", "[[1]]"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                class_lists(pd.Series([invalid]))

    def test_relative_scale_includes_exact_bin_edges(self) -> None:
        """Use linear scale, not area; include full-image and zero-area masks."""
        d = pd.DataFrame({"id": [1, 2, 3], "mask_area": [0, 841, 10000]})
        d = d.assign(dataset="V", image_area=10000)
        s = size_histogram(d)["V"]
        self.assertEqual((s["zero_area"], s["full_image"]), (1, 1))
        self.assertEqual(np.flatnonzero(s["counts"]).tolist(), [0, 29, 99])
        self.assertAlmostEqual(sum(s["percent"]), 100.0)
        with self.assertRaises(ValueError):
            size_histogram(d.assign(image_area=9999))

    def test_edge_center_density_integrates_to_one(self) -> None:
        """A point on the top right stays there after reflection and smoothing."""
        d = pd.DataFrame([["A", "1", 1, 0]], columns="dataset id center_x center_y".split())
        density = np.array(center_maps(d)["A"]["density"])
        self.assertAlmostEqual(density.mean(), 1.0)
        self.assertEqual(np.unravel_index(density.argmax(), density.shape), (0, BINS - 1))
        with self.assertRaises(ValueError):
            center_maps(d.assign(center_y=1.0001))

    def test_optimize_iou_before_thresholding(self) -> None:
        """A higher-IoU assignment can yield fewer passing matches."""
        d = pd.DataFrame(
            {
                "image": [1, 2],
                "class": ["c", "c"],
                "iou_matrix": ["[[0.99,0.51],[0.51,0.49]]", "[[0.48]]"],
            }
        )
        stats = agreement(d)
        self.assertEqual(stats["sorted_iou"], [0.99])
        self.assertEqual(stats["sorted_f1"], [0, 0.5])
        self.assertEqual(agreement(d.assign(iou_matrix="[[0.5]]"))["matches"], 2)
        with self.assertRaises(ValueError):
            agreement(d.iloc[1:])
        with self.assertRaises(ValueError):
            agreement(d.assign(iou_matrix="[[0.1,0.3],[0.4]]"))

    def test_frequency_endpoints_and_sampling_protocol(self) -> None:
        """The first prefix is always rare only under the evolving definition."""
        self.assertEqual(
            frequency_bins(np.array([0, 1, 10, 11, 100, 101])).tolist(), [-1, 0, 0, 1, 1, 2]
        )
        self.assertTrue({5000, 20000, 57263} <= set(checkpoints(57263)))
        d = pd.DataFrame({"image": range(12), "classes": ["[1,1]"] * 12})
        fixed = growth_summary(d, frozen=True)
        moving = growth_summary(d, frozen=False)
        self.assertEqual(fixed, growth_summary(d.sample(frac=1, random_state=2), frozen=True))
        self.assertEqual(fixed["distinct_pairs"], 12)
        self.assertEqual(fixed["groups"]["rare"]["mean_pct"], [0] * 12)
        self.assertEqual(moving["groups"]["rare"]["mean_pct"], [100] * 10 + [0] * 2)
        self.assertEqual(fixed["draw_counts"][0][-1], moving["draw_counts"][0][-1])

    def test_cap_controls_and_complete_trials(self) -> None:
        """Keep one detector and the specified comparison arm fixed."""
        d = self.data["evaluation_caps"]
        stats = cap_summary(d)
        self.assertEqual(stats["repetitions"], 20)
        bad = d.copy()
        bad.loc[bad.vary.eq("positive"), "max_neg"] = 51
        for frame in [d.iloc[1:], bad, d.assign(max_pos="all"), d.assign(ap_pct=101)]:
            with self.assertRaises(ValueError):
                cap_summary(frame)

    def test_continuous_rank_ap_against_sklearn(self) -> None:
        """Check the efficient rank calculation against an independent implementation."""
        rng = np.random.default_rng(173)
        for n, m in [(1, 0), (1, 99), (5, 95), (25, 6)]:
            pos, neg = rng.normal(1, 1, n), rng.normal(-1, 1, m)
            expected = average_precision_score(np.r_[np.ones(n), np.zeros(m)], np.r_[pos, neg])
            self.assertAlmostEqual(gaussian_ap(pos, neg), expected)
        with self.assertRaises(ValueError):
            gaussian_ap(np.array([]), np.ones(3))

    def test_zero_positive_trials_are_not_zero_ap(self) -> None:
        """Undefined AP changes the denominator only in the random-label design."""
        d = self.data["ap_subset"].copy()
        d["ap"] = d.ap.astype(object)
        d.loc[d.index[0], ["positives", "ap"]] = [0, "undefined"]
        with self.assertRaises(ValueError):
            subset_ap_summary(d)
        d["design"] = "bernoulli"
        point = subset_ap_summary(d)["curves"][0]["points"][0]
        self.assertEqual((point["undefined"], point["valid"]), (1, 299))
        self.assertAlmostEqual(point["ap_pct"], 100 * d.iloc[1:300].ap.astype(float).mean())
        with self.assertRaises(ValueError):
            subset_ap_summary(d.iloc[1:])
        d.loc[d.index[0], "ap"] = 0
        with self.assertRaises(ValueError):
            subset_ap_summary(d)

    def test_box_count_not_image_count(self) -> None:
        """Repeated boxes, group annotations and classes absent from training differ."""
        fields = "ImageID Source LabelName Confidence XMin XMax YMin YMax IsOccluded IsTruncated IsGroupOf IsDepiction IsInside".split()
        names = {"c": "seen", "d": "absent"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boxes.csv"
            with path.open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(fields)
                for key, flag in [("A", 1), ("A", 0), ("B", 0)]:
                    writer.writerow([key, "source", "c", 1, 0, 1, 0, 1, 0, 0, flag, 0, 0])
            d, count = box_totals(path, names)
            self.assertEqual(count, 2)
            self.assertEqual(d.train_instances.tolist(), [3, 0])
            self.assertEqual(d.train_images.tolist(), [2, 0])
            self.assertEqual(d.group_boxes.tolist(), [1, 0])
            with path.open("a", encoding="utf-8", newline="") as out:
                csv.writer(out).writerow(["A", "source", "c", 1, 0, 1, 0, 1, 0, 0, 0, 0, 0])
            with self.assertRaises(ValueError):
                box_totals(path, names)

    def test_no_ap_interpolation_or_unpaired_support(self) -> None:
        """-1 marks an unevaluable class and must survive as a gap."""
        d = self.data["ap_windows"].copy()
        d.loc[d.index[1], ["baseline_ap", "acsl_ap"]] = -1
        windows = ap_windows(d)
        self.assertIsNone(windows[0]["baseline"][1])
        self.assertIsNone(windows[0]["ACSL"][1])
        d.loc[d.index[1], "acsl_ap"] = 0
        with self.assertRaises(ValueError):
            ap_windows(d)

    def test_proposals_and_gradients_have_different_denominators(self) -> None:
        """Compute each method's own mean and reject an undefined gradient ratio."""
        d = pd.DataFrame(
            [["b", 4, 1, 4, 3.0, 8, 2.0], ["a", 9, 1, 8, 1.0, 2, 1.0]],
            columns="class train_instances window baseline_n baseline_sum eql_n eql_sum".split(),
        )
        stats = detector_profile(d, "positive_proposals")
        self.assertEqual(stats["series"]["Baseline"]["raw"], [0.125, 0.75])
        self.assertEqual(stats["series"]["EQL"]["display"], [0.5, 0.25])
        for frame in [d.assign(baseline_n=0), d.assign(eql_sum=9), d.assign(window=2)]:
            with self.assertRaises(ValueError):
                detector_profile(frame, "positive_proposals")
        with self.assertRaises(ValueError):
            detector_profile(self.data["logit_balance"].assign(ce_neg=0), "logit_balance")

    def test_pixel_inset_uses_full_denominator(self) -> None:
        """The inset order must not reorder the frequency histogram."""
        d = self.data["pixel_tail"]
        stats = pixel_distribution(d)
        self.assertEqual(stats["valid_pixels"], d.train_pixels.astype(int).sum())
        self.assertAlmostEqual(sum(stats["pixel_pct"]), 100)
        self.assertEqual(len(stats["inset"]), 6)
        self.assertEqual(stats["pixel_pct"], sorted(stats["pixel_pct"], reverse=True))
        with self.assertRaises(ValueError):
            pixel_distribution(d.assign(inset_order=1))

    def test_no_missing_epochs_or_test_curves(self) -> None:
        """Omitted values cannot be interpolated or filled by the test partition."""
        d = self.data["validation_dice"]
        for frame in [d.iloc[1:], d.assign(dsc=1.1), d.assign(split="test")]:
            with self.assertRaises(ValueError):
                dice_design(frame, False)
        with self.assertRaises(ValueError):
            dice_design(self.data["dice_schedule"].replace({"validation": "test"}), True)

    def test_restyling_does_not_recompute_endpoint(self) -> None:
        """Every detector and segmentation fixture must retain its statistics."""
        for kind, d in self.data.items():
            with self.subTest(kind=kind):
                plot = SOURCE_PLOTS[kind]
                fig, _, original = plot(d, kind, "", resolve(kind))
                plt.close(fig)
                fig, _, changed = plot(d, kind, "", resolve(kind, theme="talk", palette="mono"))
                self.assertEqual(original, changed)
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
