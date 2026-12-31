"""Tests for the segmentation overfitting figures and their measurement guards."""

from __future__ import annotations

import json
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from paperfig.voxel_examples import voxel_examples
from paperfig.voxel_logits import DRAW_LIMIT, cloud_stats, logit_blocks
from paperfig.voxel_metrics import focal_shapes, histogram_mass
from prepare_voxelbias import marker_center


class VoxelChecks(unittest.TestCase):
    """Treat signed shifts, missing markers and integer exposures as distinct quantities."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = {k: v[0] for k, v in voxel_examples(845).items()}

    def tearDown(self) -> None:
        plt.close("all")

    def draw(self, name: str, data: pd.DataFrame | None = None, mono: bool = False) -> tuple:
        """Render a single validated recipe."""
        look = resolve(name, palette="mono" if mono else None)
        with plt.rc_context(look.rc()):
            return SOURCE_PLOTS[name](self.data[name] if data is None else data, name, "", look)

    def test_training_fraction_gap_is_signed_and_missing_is_not_zero(self) -> None:
        d = self.data["voxel_budget"].iloc[:5].copy()
        d["test_dsc"] = d.test_dsc.astype(object)
        d.loc[1, "test_dsc"] = "occluded"
        with self.assertRaisesRegex(ValueError, "digitized"):
            self.draw("voxel_budget", d)
        d["protocol"] = "digitized"
        fig, _, audit = self.draw("voxel_budget", d)
        json.dumps(audit, allow_nan=False)
        first = audit["tasks"][0]
        self.assertEqual(first["occluded"]["test_dsc"], [0.5])
        self.assertAlmostEqual(first["gap"][0], d.train_dsc.iloc[0] - d.test_dsc.iloc[0])
        self.assertIsNone(first["gap"][1])
        self.assertIsNone(first["dsc_minus_harmonic_of_means"][1])
        self.assertTrue(fig.axes[0].xaxis_inverted())
        self.assertTrue(np.isnan(fig.axes[0].lines[0].get_ydata()[1]))

    def test_impossible_or_unmatched_exposures(self) -> None:
        d = self.data["voxel_budget"].copy()
        with self.assertRaisesRegex(ValueError, "same training"):
            self.draw("voxel_budget", d.iloc[:-1])
        d.loc[0, "n_train"] = 1
        with self.assertRaisesRegex(ValueError, "Counts"):
            self.draw("voxel_budget", d)

    def test_focal_positive_component_and_domain(self) -> None:
        p = np.array([0.5, 1.0])
        ce, dice = focal_shapes(p, 2)
        np.testing.assert_allclose(ce, [np.log(2) / 4, 0])
        np.testing.assert_allclose(dice, [1 / 12, 0])
        for bad, gamma in [([0, 1], 0), ([1.1], 0), ([1], -1)]:
            with self.assertRaises(ValueError):
                focal_shapes(np.array(bad), gamma)

    def test_broken_bar_only_for_extreme_background(self) -> None:
        d = self.data["voxel_counts"].copy()
        self.assertTrue(self.draw("voxel_counts", d)[2]["background_break"])
        d.loc[0, "count"] = d["count"].iloc[6]
        a = self.draw("voxel_counts", d)[2]
        self.assertFalse(a["background_break"])
        self.assertEqual(a["rare_ids"], [4, 5, 8, 9, 10, 11, 12, 13])
        d.loc[0, "rare"] = 1
        with self.assertRaises(ValueError):
            self.draw("voxel_counts", d)

    def test_mass_is_normalized_by_class_and_bin_alignment_is_exact(self) -> None:
        d = self.data["voxel_intensity"].copy()
        blocks = histogram_mass(d)
        self.assertEqual(len(blocks), 6)
        for _, _, edges, hist, totals in blocks:
            for label, values in hist.items():
                self.assertAlmostEqual(values.sum(), 1)
                self.assertEqual(len(values), len(edges) - 1)
                self.assertAlmostEqual((values * totals[label]).sum(), totals[label])
        changed = d.index[d.label.eq("Tumor") & d.channel.eq("T1")]
        d.loc[changed, ["left", "right"]] += 0.0001
        with self.assertRaisesRegex(ValueError, "bin edges"):
            histogram_mass(d)

    def test_crossing_zero_and_logit_translation(self) -> None:
        d = pd.DataFrame(
            [["s1", "0", "train", 1, 7], ["s2", "0", "test", 0, -2]],
            columns="subject voxel phase z0 z1".split(),
        )
        a, _ = cloud_stats(d, ["z0", "z1"], 1)
        self.assertEqual((a["shift"], a["absolute_shift"], a["margin_shift"]), (-9, -5, -8))
        self.assertEqual(a["test"]["strict_errors"], 1)
        d.loc[1, ["z0", "z1"]] += 8
        b, _ = cloud_stats(d, ["z0", "z1"], 1)
        self.assertEqual(b["shift"], -1)
        self.assertEqual(b["margin_shift"], a["margin_shift"])

    def test_sample_never_changes_statistics_or_follows_row_order(self) -> None:
        n = DRAW_LIMIT + 11
        d = pd.DataFrame(
            dict(
                subject=["a"] * n + ["b"] * n,
                voxel=list(map(str, range(n))) * 2,
                phase=["train"] * n + ["test"] * n,
                z0=np.arange(n * 2),
                z1=np.arange(n * 2),
            )
        )
        a, x = cloud_stats(d, ["z0", "z1"], 0)
        b, y = cloud_stats(d.sample(frac=1, random_state=92), ["z0", "z1"], 0)
        self.assertEqual(a, b)
        self.assertEqual(a["train"]["ties"], n)
        self.assertEqual(a["train"]["means"][0], (n - 1) / 2)
        self.assertEqual(len(x["train"]), DRAW_LIMIT)
        np.testing.assert_equal(x["train"], y["train"])

    def test_protect_paired_test_voxels_and_isolated_subjects(self) -> None:
        d = self.data["voxel_shift"].copy()
        with self.assertRaisesRegex(ValueError, "Every test voxel"):
            logit_blocks(d.drop(d.index[d.phase == "test"][0]), 2, False)
        with self.assertRaisesRegex(ValueError, "discard"):
            logit_blocks(d.assign(z2=0), 2, False)
        d.loc[d.subject == "test0", "subject"] = "train0"
        d.loc[d.phase == "test", "voxel"] = "x" + d.loc[d.phase == "test", "voxel"]
        with self.assertRaisesRegex(ValueError, "crosses"):
            logit_blocks(d, 2, False)

    def test_methods_share_train_and_test_support(self) -> None:
        d = self.data["organ_methods"]
        with self.assertRaisesRegex(ValueError, "must share training"):
            logit_blocks(d.iloc[1:], 3, True)
        with self.assertRaisesRegex(ValueError, "reference"):
            bad = d.copy()
            bad.loc[0, ["label", "class_name"]] = [1, "Kidney"]
            logit_blocks(bad, 3, True)

    def test_aggregate_cannot_drop_a_class_in_one_setting(self) -> None:
        d = self.data["voxel_delta"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.draw("voxel_delta", d.iloc[:-1])
        raw = self.data["voxel_shift"]
        focus = raw[(raw.fraction == 1) & (raw.label == 1)]
        a, _ = cloud_stats(focus, ["z0", "z1"], 1)
        b = d[(d.dataset == "Set A") & (d.fraction == 1) & (d.label == 1)]["shift"].item()
        self.assertAlmostEqual(a["shift"], b)

    def test_blank_patch_is_not_a_marker(self) -> None:
        y, x = np.indices((80, 80))
        r = np.hypot(y - 30, x - 20)
        mask = (r >= 2.5) & (r <= 5.3)
        pos, score = marker_center(mask, 20, 10, 65, False)
        self.assertEqual(pos, 30)
        self.assertGreater(score, 10)
        self.assertLess(marker_center(mask, 40, 10, 65, False)[1], 10)

    def test_all_recipes_render_and_serialize(self) -> None:
        for key in self.data:
            with self.subTest(key=key):
                fig, caption, stats = self.draw(key, mono=True)
                self.assertTrue(caption)
                json.dumps(stats, allow_nan=False)
                fig.canvas.draw()
                plt.close(fig)
