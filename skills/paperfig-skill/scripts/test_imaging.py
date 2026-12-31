"""Reference calculations and failure cases for imbalanced imaging tasks."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperfig.imaging_examples import imaging_examples
from paperfig.mask_checks import _hits, masks, overlap, surface_distances
from paperfig.metric_conventions import detection_metrics, tie_integrals
from paperfig.patient_checks import binary_scores, patient_estimates
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from prepare_pitfalls import _occupancy, convert, printed_tables


class ImagingAudit(unittest.TestCase):
    """Check exact quantities independently of Matplotlib and paper assets."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.examples = {k: v[0] for k, v in imaging_examples(23).items()}

    def tearDown(self) -> None:
        plt.close("all")

    def draw(self, kind: str, data: pd.DataFrame | None = None, mono: bool = False) -> tuple:
        """Use the same dispatcher as the public command."""
        look = resolve(kind, palette="mono" if mono else None)
        with plt.rc_context(look.rc()):
            return SOURCE_PLOTS[kind](self.examples[kind] if data is None else data, kind, "", look)

    def test_objects_are_not_pixel_recall(self) -> None:
        gt = np.zeros((14, 14), bool)
        gt[1:10, 1:8] = gt[5, 11] = gt[9, 11:13] = True
        first = np.zeros_like(gt)
        first[1:9, 1:8] = True
        second = np.zeros_like(gt)
        second[2:9, :9] = True
        second[:, 11:] = gt[:, 11:]
        self.assertEqual(_hits(gt, first), (1, 3))
        self.assertEqual(_hits(gt, second), (3, 3))
        self.assertAlmostEqual(overlap(gt, first)["dice"], 112 / 122)
        self.assertAlmostEqual(overlap(gt, second)["dice"], 104 / 132)
        self.assertEqual(_hits(np.eye(3, dtype=bool), np.ones((3, 3), bool)), (3, 3))

    def test_distance_conventions_and_empty(self) -> None:
        pred = np.zeros((14, 14), bool)
        gt = pred.copy()
        self.assertIsNone(overlap(gt, pred)["dice"])
        with self.assertRaises(ValueError):
            surface_distances(gt, pred)
        gt[9:12, 9:12] = pred[9:12, 9:12] = True
        gt[1, 1] = True
        scores = surface_distances(gt, pred)
        self.assertEqual(scores["boundary_sizes"], [9, 8])
        self.assertAlmostEqual(scores["hd"], math.sqrt(128))
        self.assertAlmostEqual(scores["hd95"], math.sqrt(128) * 0.6)
        self.assertAlmostEqual(scores["pooled_p95"], math.sqrt(128) * 0.2)
        self.assertEqual(surface_distances(pred, gt)["hd95"], scores["hd95"])
        with self.assertRaises(ValueError):
            overlap(pred, gt.astype(float))

    def test_full_binary_coordinates_required(self) -> None:
        data = self.examples["mask_edges"]
        for broken in [
            data.iloc[1:],
            pd.concat([data, data.iloc[:1]]),
            data.assign(row=data.row + 1),
            data.assign(first=0.5),
        ]:
            with self.assertRaises(ValueError):
                masks(broken, ["reference", "first"])
        with self.assertRaises(ValueError):
            self.draw("mask_size", self.examples["mask_size"].assign(second=0))
        with self.assertRaises(ValueError):
            self.draw("mask_artifact", self.examples["mask_artifact"].assign(flag=0))

    def test_count_orientation_and_missing_denominators(self) -> None:
        v = binary_scores(15, 5, 4980, 95000)
        self.assertEqual(v["accuracy"], 0.95015)
        self.assertAlmostEqual(v["precision"], 1 / 333)
        self.assertEqual(v["recall"], 0.75)
        self.assertAlmostEqual(v["balanced_accuracy"], 0.850095019)
        self.assertAlmostEqual(v["mcc"], 0.045451321)
        self.assertIsNone(binary_scores(0, 5, 0, 100)["mcc"])
        self.assertIsNone(binary_scores(0, 5, 0, 100)["precision"])
        with self.assertRaises(ValueError):
            binary_scores(0, 0, 12, 3)
        self.assertTrue(all(v is None for v in detection_metrics(0, 0, 0).values()))
        self.assertEqual(detection_metrics(0, 0, 2), {"sensitivity": 0, "ppv": None, "f1": 0})
        self.assertEqual(detection_metrics(0, 3, 0), {"sensitivity": None, "ppv": 0, "f1": 0})
        with self.assertRaises(ValueError):
            self.draw("empty_cases", self.examples["empty_cases"].iloc[1:])

    def test_per_subject_versus_per_image(self) -> None:
        simple = pd.DataFrame(
            [("A", 1, 1, 0), ("A", 2, 1, 0.5), ("B", 1, 1, 1)],
            columns="patient image count dice".split(),
        )
        aggregate = pd.DataFrame(
            [("A", "aggregate", 2, 0.25), ("B", "aggregate", 1, 1)], columns=simple.columns
        )
        for table in [simple, aggregate]:
            stats = patient_estimates(table)
            self.assertEqual(stats["patient_mean"], 0.625)
            self.assertEqual(stats["image_mean"], 0.5)
        for broken in [
            pd.concat([simple, aggregate]),
            pd.concat([simple, simple.iloc[:1]]),
            simple.assign(count=2),
            simple.assign(dice=np.nan),
            aggregate.assign(count=10**15),
        ]:
            with self.assertRaises(ValueError):
                patient_estimates(broken)
        with self.assertRaises(ValueError):
            self.draw("patient_dots", aggregate.rename(columns={"dice": "value"}))

    def test_dots_are_visible_and_do_not_reweight_patients(self) -> None:
        raw = self.examples["patient_dots"]
        fig, _, stats = self.draw("patient_dots")
        self.assertEqual(sum(stats["counts"]), len(raw))
        self.assertEqual(stats["quartiles"], np.quantile(raw.value, [0.25, 0.5, 0.75]).tolist())
        ax = fig.axes[1]
        self.assertGreater(min(x.get_zorder() for x in ax.collections), ax.patches[0].get_zorder())
        self.assertEqual(sum(len(x.get_offsets()) for x in ax.collections), len(raw))

    def test_conventions_and_tie_order(self) -> None:
        s = np.array([0.95, 0.9, 0.8, 0.8, 0.7])
        v = tie_integrals(s, np.array([1, 0, 1, 0, 1]), 4)
        swapped = tie_integrals(s, np.array([1, 0, 0, 1, 1]), 4)
        self.assertEqual(v["grouped"], swapped["grouped"])
        self.assertNotEqual(v["ranked"], swapped["ranked"])
        self.assertAlmostEqual(v["ranked"]["envelope"], 17 / 30)
        self.assertAlmostEqual(v["ranked"]["trapezoid"], 8 / 15)
        self.assertAlmostEqual(v["grouped"]["envelope"], 0.55)
        self.assertAlmostEqual(v["grouped"]["trapezoid"], 0.5125)
        self.assertAlmostEqual(v["grouped"]["right_step"], 0.525)
        self.assertEqual(v["grouped"]["recall"][-1], 0.75)
        for match in ["A", "D", "missing"]:
            data = self.examples["ap_ties"].copy()
            data.loc[data.id == "p3", "match"] = match
            with self.assertRaises(ValueError):
                self.draw("ap_ties", data)

    def test_fixed_ece_bins_and_dot_weights(self) -> None:
        frames = []
        for n in [99, 100, 101]:
            frames.append(pd.DataFrame({"n": n, "id": range(n), "correct": 1, "confidence": 0.7}))
        d = pd.concat(frames)
        fig, _, stats = self.draw("ece_size", d)
        self.assertEqual(stats["per_dot"], 2)
        for n, collection in zip([99, 100, 101], fig.axes[0].collections):
            self.assertAlmostEqual(collection.get_sizes().sum(), 10 * n / 2)
            block = stats["summaries"][str(n)]
            self.assertEqual(block["count"][6], n)
            self.assertAlmostEqual(block["ece"], 0.3)
        for broken in [d.iloc[1:], d.assign(correct=2), d.assign(confidence=0)]:
            with self.assertRaises(ValueError):
                self.draw("ece_size", broken)

    def test_costs_and_data_are_distinct(self) -> None:
        data = self.examples["grade_cost"]
        _, _, results = self.draw("grade_cost", data)
        self.assertEqual(results["first"]["accuracy"], results["second"]["accuracy"])
        self.assertEqual(results["first"]["expected_cost"], 1)
        self.assertEqual(results["second"]["expected_cost"], 0.25)
        with self.assertRaises(ValueError):
            self.draw("grade_cost", data.assign(cost_first=1))
        with self.assertRaises(ValueError):
            self.draw("grade_cost", data.assign(second=data["first"]))

    def test_palette_does_not_change_statistics(self) -> None:
        for kind in self.examples:
            with self.subTest(kind=kind):
                a, b = self.draw(kind), self.draw(kind, mono=True)
                self.assertEqual(a[2], b[2])
                plt.close(a[0])
                plt.close(b[0])

    def test_cell_centers_and_nested_rectangles(self) -> None:
        frame = (2, 12, 5, -5)
        ring = _occupancy("2 7 5 5 re\n6 8 -3 3 re\nf\n", frame, 5)
        self.assertEqual(int(ring.sum()), 16)
        self.assertFalse(ring[2, 2])
        small = _occupancy("1 0 0 1 2 12 cm\n0 0 m\n1 0 l\n1 -1 l\n0 -1 l\nh\nf\n", frame, 5)
        self.assertEqual(int(small.sum()), 1)
        self.assertTrue(small[0, 0])

    def test_printed_rounding_is_not_silently_corrected(self) -> None:
        labels = "TP FN\n15\n4,980 95,000\n5\nPositive\nAccuracy = 0.95 BA = 0.85 MCC = 0.05"
        cases = (
            "Img 100 Img 30 Img 20 Img 20 Img 35 DSCall = 0.8 "
            "DSCpatient1 = 0.9 DSCpatient2 = 0.5 DSCpatient3 = 0.5 "
            "DSCpatient4 = 0.4 DSChierarchical = 0.6 DSCpatient5 = 0.8"
        )
        tables, report = printed_tables(labels, cases)
        self.assertEqual(tables["patient_means"].dice.tolist(), [0.9, 0.5, 0.5, 0.4, 0.8])
        self.assertAlmostEqual(report["patient_means"]["image_mean"], 151 / 205)
        self.assertEqual(report["printed_means"], [0.8, 0.6])
        self.assertTrue(report["rounding_compatible"])
        a, b = report["common_offset_open_interval"]
        self.assertLess(a, 0.02)
        self.assertGreater(b, 0.02)
        _, bad = printed_tables(labels, cases.replace("0.8 ", "0.9 ", 1))
        self.assertFalse(bad["rounding_compatible"])

    def test_wrong_edition_fails_before_pdf_parsing(self) -> None:
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.pdf"
            src.write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                convert(src, Path(tmp) / "out")
            self.assertFalse((Path(tmp) / "out").exists())


if __name__ == "__main__":
    unittest.main()
