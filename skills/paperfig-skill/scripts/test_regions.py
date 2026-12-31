"""Analytical, protocol and round-trip tests for the six region-size recipes."""

from __future__ import annotations

import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import rel_entr

from paperfig.region_compare import radar_data
from paperfig.region_examples import region_examples
from paperfig.region_overlay import decode_png, encode_png, inspect_cases
from paperfig.region_terms import penalties
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
from prepare_overlays import convert as pack
from prepare_regionsize import METHODS, read_summary


class RegionChecks(unittest.TestCase):
    """Check curve equations, panel units and paired sample requirements."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = {k: v[0] for k, v in region_examples(42).items()}

    def tearDown(self) -> None:
        plt.close("all")

    def draw(self, key: str, data: pd.DataFrame | None = None, mono: bool = False) -> tuple:
        """Render one plot with user-controlled styling."""
        look = resolve(key, palette="mono" if mono else None)
        with plt.rc_context(look.rc()):
            return SOURCE_PLOTS[key](self.samples[key] if data is None else data, key, "", look)

    def test_binary_proportions_and_infinite_limits(self) -> None:
        q = np.array([0, 0.05, 0.1, 0.25, 0.9, 1.0])
        v = penalties(q, 0.1)
        np.testing.assert_allclose(v["KL"], rel_entr(0.1, q) + rel_entr(0.9, 1.0 - q), atol=1e-15)
        self.assertTrue(np.isposinf(v["KL"][[0, -1]]).all())
        self.assertEqual(v["L1"][2], 0)
        self.assertAlmostEqual(v["L1"][-1], 0.9)
        self.assertAlmostEqual(v["L1_sum"][-1], 1.8)
        self.assertAlmostEqual(v["DB"][0], np.log(0.19))
        self.assertAlmostEqual(v["DB1"][0], np.log(0.1))
        self.assertAlmostEqual(v["DB"][4], 0)
        for target in [0, 1, np.nan, -0.5]:
            with self.assertRaises(ValueError):
                penalties(q, target)
        with self.assertRaises(ValueError):
            self.draw("region_penalties", self.samples["region_penalties"].iloc[1:])

    def test_logit_scaling_not_division(self) -> None:
        fig, _, v = self.draw("region_temperature")
        self.assertEqual([s["slope_at_zero"] for s in v["curves"]], [0.25, 1.25, 2.5, 5.0])
        for line in fig.axes[0].lines:
            x, y = line.get_data()
            self.assertEqual(y[x == 0].item(), 0.5)
            np.testing.assert_allclose(y + y[::-1], 1.0, atol=1e-12)
        with self.assertRaises(ValueError):
            self.draw("region_temperature", self.samples["region_temperature"].iloc[:-1])

    def test_radar_bounds_are_not_chosen_from_the_best_score(self) -> None:
        data = self.samples["region_radar"]
        info = radar_data(data)
        a, b = np.array(info["bounds"]).T
        np.testing.assert_allclose(np.asarray(info["scaled"]) * (b - a) + a, info["dsc"])
        for col, v in [("phase", "test"), ("network", "B"), ("low", 0.1), ("high", 1), ("dsc", 0)]:
            d = data.copy()
            d.loc[0, col] = v
            with self.assertRaises(ValueError):
                radar_data(d)
        with self.assertRaises(ValueError):
            radar_data(data.iloc[:-1])

    def test_complete_lambda_grid_and_nonpositive_weight(self) -> None:
        d = self.samples["region_lambda"]
        for bad in [d.iloc[1:], d.assign(weight=-d.weight)]:
            with self.assertRaises(ValueError):
                self.draw("region_lambda", bad)
        data = d[~d.method.isin(["DBCE", "RCE (KL)"])].copy()
        data.loc[0, "dsc"] = 0
        fig, _, v = self.draw("region_lambda", data)
        self.assertEqual(v["weights"], [0.001, 0.01, 0.1, 1.0, 10.0])
        self.assertEqual(fig.axes[0].get_xscale(), "log")
        self.assertLessEqual(fig.axes[0].get_ylim()[0], 0)
        self.assertEqual(fig.axes[0].lines[1].get_color(), resolve("region_lambda").color(3))

    def test_paired_cases_and_constant_columns(self) -> None:
        d = self.samples["dsc_violin"]
        with self.assertRaises(ValueError):
            self.draw("dsc_violin", d.iloc[1:])
        changed = d.copy()
        changed.loc[0, "unit"] = "slice"
        with self.assertRaises(ValueError):
            self.draw("dsc_violin", changed)
        _, _, v = self.draw("dsc_violin", d.assign(dsc=1))
        self.assertTrue(all(b["mean_pct"] == 100 and b["constant"] for b in v["summary"]))

    def test_lossless_png_and_mask_restrictions(self) -> None:
        for binary in [True, False]:
            data = np.arange(50).reshape((10, 5)).astype(np.uint8)
            if binary:
                data = data % 2 == 1
            raw = base64.b64decode(encode_png(data))
            np.testing.assert_array_equal(data, decode_png(raw, binary))
        with self.assertRaises(ValueError):
            decode_png(raw, True)
        with self.assertRaises(ValueError):
            decode_png(b"not an image", True)

    def test_per_case_geometry_and_keys(self) -> None:
        d = self.samples["mask_overlay"]
        for bad in [d.iloc[1:], d.assign(png="invalid"), d.assign(method="GT")]:
            with self.assertRaises(ValueError):
                inspect_cases(bad)
        smaller = d.copy()
        smaller.loc[1, "png"] = encode_png(np.ones((3, 4), bool))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            inspect_cases(smaller)
        empty = d[d.case == "C0"].copy()
        empty.loc[empty.role != "image", "png"] = encode_png(np.zeros((96, 112), bool))
        _, _, v = self.draw("mask_overlay", empty)
        self.assertTrue(all(s["dice"] is None for s in v["cases"][0]["scores"].values()))

    def test_manifest_packs_no_paths_and_checks_alignment(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.arange(64, dtype=np.uint8).reshape(8, 8)
            Image.fromarray(image).save(root / "input.png")
            Image.fromarray(image > 22).save(root / "case.png")
            records = [
                ("a", "Scene 1", "fill", "image", "-", "input.png"),
                ("a", "Scene 1", "fill", "reference", "-", "case.png"),
                ("a", "Scene 1", "fill", "prediction", "X", "case.png"),
                ("a", "Scene 1", "fill", "prediction", "Y", "case.png"),
            ]
            d = pd.DataFrame(records, columns="case label display role method file".split())
            manifest = root / "manifest.csv"
            d.to_csv(manifest, index=False)
            result = pack(manifest, root / "packed")
            self.assertEqual(result["methods"], ["X", "Y"])
            csv = root / "packed" / "mask_overlay.csv"
            self.assertNotIn("input.png", csv.read_text(encoding="utf8"))
            _, _, stats = self.draw("mask_overlay", pd.read_csv(csv))
            self.assertEqual(stats["cases"][0]["scores"]["X"]["dice"], 1)
            for bad in ["../outside.png", "https://invalid.example/image.png", "test.bmp"]:
                d.loc[0, "file"] = bad
                d.to_csv(manifest, index=False)
                with self.assertRaisesRegex(ValueError, "relative PNG"):
                    pack(manifest, root / "broken")
                self.assertFalse((root / "broken").exists())

    def test_table_spacing_preserves_adjacent_scores_and_sd(self) -> None:
        body = "\n".join(f"{name}  89.3 ± 0.7    80.7 ± 1.1" for name in METHODS)
        result = read_summary(body.replace("RCE", "RCE(L1 )"), 2, True)
        self.assertEqual(result["RCE"], [(89.3, 0.7), (80.7, 1.1)])
        with self.assertRaises(ValueError):
            read_summary(body.split("\n", 1)[1], 2)

    def test_restyling_preserves_numeric_outputs(self) -> None:
        for key in self.samples:
            with self.subTest(key=key):
                first = self.draw(key)
                second = self.draw(key, mono=True)
                self.assertEqual(first[2], second[2])
                plt.close(first[0])
                plt.close(second[0])


if __name__ == "__main__":
    unittest.main()
