"""Fed-GraB: measurement boundaries, source geometry and styling invariance."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paperfig.data import load_csv
from paperfig.grab_examples import grab_examples
from paperfig.grab_statistics import gradient_logs, prior_logs
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from prepare_fgrab import _grid, convert


class FedGrabTests(unittest.TestCase):
    """Exercise reductions independently of the PDF and of the plot appearance."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = {k: v[0] for k, v in grab_examples(173).items()}

    def tearDown(self) -> None:
        plt.close("all")

    @staticmethod
    def draw(name: str, frame: pd.DataFrame) -> tuple:
        """Return an isolated rendering for inspecting the statistics and coordinates."""
        return SOURCE_PLOTS[name](frame, name, "", resolve(name, palette="source"))

    @staticmethod
    def increments() -> pd.DataFrame:
        """Two methods and two devices with hand-computable magnitudes."""
        rows = [
            (m, c, t, p, n)
            for m in ("Ours", "Eqlv2")
            for c, t, p, n in [(0, 1, 3, 1), (1, 1, 0, 2), (0, 2, 1, 2), (1, 2, 5, 0)]
        ]
        return pd.DataFrame(rows, columns="method client iteration positive negative".split())

    def test_accumulate_per_client_then_compute_dispersion(self) -> None:
        d = self.increments().sample(frac=1, random_state=7)
        pop = gradient_logs(d, "grab_clients")
        np.testing.assert_allclose(pop.delta, [0, 2, 0, 2])
        np.testing.assert_allclose(pop.sd, [2, 1, 2, 1])
        sample = gradient_logs(d, "grab_clients", ddof=1)
        np.testing.assert_allclose(sample.sd, pop.sd * np.sqrt(2))

    def test_refuse_missing_or_inconsistent_increments(self) -> None:
        d = self.increments()
        for bad in (
            d.iloc[:-1],
            d.assign(positive=-1),
            d.assign(iteration=d.iteration * 2),
            d.assign(split="test"),
            d.assign(label=d.client),
            d.assign(seed=d.client),
        ):
            with self.assertRaises(ValueError):
                gradient_logs(bad, "grab_clients")

    def test_priors_normalize_and_recall_uses_true_tail_denominator(self) -> None:
        d = pd.DataFrame(
            {
                "ratio": [8] * 3,
                "round": [1] * 3,
                "label": [1, 2, 3],
                "norm": [4, 1, 0],
                "count": [8, 1, 1],
                "true_tail": [0, 1, 1],
                "predicted_tail": [0, 1, 0],
            }
        )
        values = prior_logs(d).set_index("metric").value
        self.assertAlmostEqual(values["distance"], np.sqrt(0.02))
        self.assertAlmostEqual(values["recall"], 0.5)
        for bad in (
            d.assign(norm=0),
            d.assign(true_tail=0),
            d.assign(seed=d.label),
            d.assign(split="test"),
            d.assign(predicted_tail=2),
            pd.concat([d, d.assign(round=2, count=3)]),
        ):
            with self.assertRaises(ValueError):
                prior_logs(bad)

    def test_read_off_distances_are_not_probability_distances(self) -> None:
        d = self.data["grab_prior"].copy()
        d.loc[d.metric == "distance", "value"] = 3.9
        with self.assertRaisesRegex(ValueError, "probability"):
            self.draw("grab_prior", d)
        _, _, stats = self.draw("grab_prior", d.iloc[1:].assign(basis="digitized"))
        self.assertEqual(stats["max_distance"], 3.9)
        self.assertEqual(len(stats["support"]), 6)

    def test_no_phantom_overlap_for_scope(self) -> None:
        d = self.data["grab_scope"].copy()
        part = d[~((d.method == "Global-SGB") & (d["round"] > 400))]
        with self.assertRaises(ValueError):
            self.draw("grab_scope", part)
        _, _, report = self.draw("grab_scope", part.assign(basis="digitized"))
        self.assertEqual(report["last_common_round"], 400)
        bad = d.assign(round=d["round"] + 1000 * (d.method == "Local-SGB"), basis="digitized")
        with self.assertRaises(ValueError):
            self.draw("grab_scope", bad)

    def test_reject_mixed_evidence_negative_sd_and_unpaired_steps(self) -> None:
        d = self.data["grab_clients"].copy()
        for bad in [
            d.assign(sd=-0.1),
            d.iloc[1:],
            d.assign(basis=np.where(d.iteration == 2, "sample", "population")),
        ]:
            with self.assertRaises(ValueError):
                self.draw("grab_clients", bad)
        _, _, report = self.draw("grab_clients", d.iloc[1:].assign(basis="digitized"))
        self.assertEqual(report["basis"], "digitized")

    def test_integer_training_counts_vs_drawing_heights(self) -> None:
        d = self.data["grab_class"].copy()
        d["count"] = d["count"] + 0.1
        with self.assertRaises(ValueError):
            self.draw("grab_class", d)
        _, caption, _ = self.draw("grab_class", d.assign(basis="digitized"))
        self.assertIn("近似", caption)
        with self.assertRaises(ValueError):
            self.draw("grab_class", d.assign(basis="digitized", baseline=70))

    def test_suffix_and_reference_must_be_fixed(self) -> None:
        d = self.data["grab_suffix"]
        for bad in [d.iloc[1:], d.assign(last=8), d.assign(dpa=d.accuracy)]:
            with self.assertRaises(ValueError):
                self.draw("grab_suffix", bad)
        target = self.data["grab_target"]
        with self.assertRaises(ValueError):
            self.draw("grab_target", target[target.target != 0])

    def test_ratio_grid_never_invents_ten(self) -> None:
        d = self.data["grab_sweep"]
        _, _, report = self.draw("grab_sweep", d)
        self.assertNotIn(10, report["ratios"])
        self.assertEqual(len(report["ratios"]), 13)
        with self.assertRaises(ValueError):
            self.draw("grab_sweep", d.iloc[:-1])

    def test_grid_requires_explicit_zeros_and_stable_order(self) -> None:
        d = self.data["grab_matrix"]
        with self.assertRaises(ValueError):
            self.draw("grab_matrix", d.iloc[1:])
        sample = d[(d.client < 2) & (d.label < 3)].copy()
        sample["count"] = np.where(sample.label.eq(2), 4, 1)
        _, _, report = self.draw("grab_matrix", sample.sample(frac=1, random_state=6))
        self.assertEqual(report["Set 10"]["class_order"], [2, 0, 1])
        self.assertEqual(report["Set 100"]["class_counts"], [8, 2, 2])

    def test_crossing_permissions_are_template_specific(self) -> None:
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "records.csv"
            self.data["grab_matrix"].to_csv(p, index=False)
            load_csv(p, "grab_matrix", False)
            with self.assertRaisesRegex(ValueError, "dataset"):
                load_csv(p, "grab_trace", False)
            self.data["grab_prior"].assign(split="test").to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "training"):
                load_csv(p, "grab_prior", False)

    def test_pdf_grid_and_checksum_fail_closed(self) -> None:
        np.testing.assert_array_equal(_grid(np.array([1.01, 2.99]), 0.02), [1, 3])
        for x in ([0, 0.01], [3.5, 4.0], [2, 1]):
            with self.assertRaises(ValueError):
                _grid(np.asarray(x), 0.03)
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "wrong.pdf"
            pdf.write_bytes(b"not the published file")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                convert(pdf, Path(tmp) / "never")
            self.assertFalse((Path(tmp) / "never").exists())

    def test_palette_is_independent_of_measurements(self) -> None:
        for name, frame in self.data.items():
            with self.subTest(recipe=name):
                checks = []
                for palette in ("source", "mono"):
                    look = resolve(name, palette=palette)
                    with plt.rc_context(look.rc()):
                        fig, caption, report = SOURCE_PLOTS[name](frame, name, "", look)
                        fig.canvas.draw()
                        self.assertTrue(caption)
                        checks.append(json.dumps(report, allow_nan=False))
                        plt.close(fig)
                self.assertEqual(*checks)
