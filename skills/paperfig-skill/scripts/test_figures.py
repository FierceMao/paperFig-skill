"""Small numerical fixtures and refusal tests for PaperFig."""

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figures as pf
from gallery import REFERENCES, examples
from paperfig.comparison import holm_adjust
from paperfig.data import paired_scores
from paperfig.style import PRESETS, read_style, resolve


class FigureTests(unittest.TestCase):
    """Exercise invariants that affect scientific interpretation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Use the same examples as the public catalogue."""
        plt.switch_backend("Agg")
        cls.data = {k: v[0] for k, v in examples().items()}

    def tearDown(self) -> None:
        """Close even partially constructed figures on validation errors."""
        plt.close("all")

    def test_examples_match_catalogue(self) -> None:
        """Require example fields and sources for every implemented style."""
        atlas = json.loads(pf.STYLE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(set(self.data), set(pf.PLOTS))
        self.assertEqual(set(atlas["styles"]), set(pf.PLOTS))
        for item in atlas["styles"].values():
            self.assertTrue(item["sources"])
            for key, loc in item["sources"]:
                paper = atlas["papers"][key]
                if paper.get("kind") == "manuscript":
                    self.assertEqual(item["mode"], "manuscript")
                    self.assertIsNone(paper["url"])
                else:
                    self.assertTrue(loc and paper["url"].startswith("https://"))

    def test_reject_missing_or_duplicate_pair(self) -> None:
        """Do not average duplicate folds or drop a missing baseline."""
        d = self.data["cd"]
        for bad in (d.iloc[1:], pd.concat([d, d.iloc[[0]]])):
            with self.assertRaises(ValueError):
                paired_scores(bad)

    def test_ranks_and_holm(self) -> None:
        """Check average ties and restoration of original hypothesis order."""
        d = pd.DataFrame(
            {
                "dataset": list("aaabbb"),
                "method": list("ABCABC"),
                "value": [0.7, 0.7, 0.4, 0.9, 0.6, 0.3],
            }
        )
        _, _, stats = pf.plot_ranks(d, "rankmap", "", resolve("rankmap"))
        self.assertEqual(stats["mean_ranks"], {"A": 1.25, "B": 1.75, "C": 3.0})
        np.testing.assert_allclose(holm_adjust(np.array([0.04, 0.01, 0.025])), [0.05, 0.03, 0.05])

    def test_known_precision_recall(self) -> None:
        """Use a nontrivial ranking where AP differs from trapezoidal area."""
        d = pd.DataFrame(
            {
                "id": list("abcd"),
                "method": ["M"] * 4,
                "truth": [0, 0, 1, 1],
                "score": [0.1, 0.4, 0.35, 0.8],
            }
        )
        _, _, stats = pf.plot_predictions(d, "pr", "", resolve("pr"))
        self.assertAlmostEqual(stats["M"]["AP"], (1 + 2 / 3) / 2)
        _, _, stats = pf.plot_predictions(d, "roc", "", resolve("roc"))
        self.assertAlmostEqual(stats["M"]["ROC-AUC"], 0.75)

    def test_truth_alignment_and_probability_range(self) -> None:
        """Matching counts do not guarantee matching outcomes."""
        d = self.data["pr"].copy()
        d.loc[0, "truth"] = 1 - d.loc[0, "truth"]
        with self.assertRaisesRegex(ValueError, "Conflicting truth"):
            pf.plot_predictions(d, "pr", "", resolve("pr"))
        with self.assertRaises(ValueError):
            pf.plot_predictions(
                self.data["pr"].assign(score=1.01), "calibration", "", resolve("calibration")
            )

    def test_fixed_baseline(self) -> None:
        """A missing reference setting cannot be interpolated."""
        with self.assertRaisesRegex(ValueError, "Reference x"):
            pf.plot_trends(self.data["sensitivity"], "sensitivity", "2", resolve("sensitivity"))

    def test_negative_effect_preserved(self) -> None:
        """Check units, sign and ties for a two-dataset ablation."""
        d = pd.DataFrame(
            {
                "dataset": list("aabb"),
                "metric": ["F1"] * 4,
                "method": ["Full", "Other"] * 2,
                "value": [0.70, 0.75, 0.68, 0.68],
            }
        )
        _, _, stats = pf.plot_ablation(d, "ablation", "Full", resolve("ablation"))
        self.assertAlmostEqual(stats["F1"]["Other"]["mean_pp"], -2.5)
        self.assertEqual(stats["F1"]["Other"]["wins_ties_losses"], [0, 1, 1])

    def test_reject_different_meshes(self) -> None:
        """A boundary comparison requires the same complete grid."""
        d = self.data["boundary"].copy()
        changed = (d.method == "Original") & (d.role == "grid")
        d.loc[changed, "x"] += 0.03
        with self.assertRaisesRegex(ValueError, "identical grid"):
            pf.plot_spatial(d, "boundary", "", resolve("boundary"))

    def test_input_provenance_and_overwrite(self) -> None:
        """Reject mixed protocols, accidental demo promotion or overwrite."""
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "x.csv", Path(tmp) / "plot"
            d = self.data["cd"]
            d.assign(fold=range(len(d))).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "fold"):
                pf.render("cd", path, out, "demo")
            d.assign(demo=173).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "demo"):
                pf.render("cd", path, out, "demo")
            pf.render("cd", path, out, "example", demo=True, formats=("svg",))
            self.assertIn("DEMO", (out / "cd.svg").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "already exists"):
                pf.render("cd", path, out, "example", demo=True)

    def test_merge_and_print_override(self) -> None:
        """Retain shape choices when overriding the color and layout presets."""
        config = {
            "theme": "talk",
            "series": {"M": {"color": "#e02673", "marker": "s"}},
            "roles": {"minority": {"color": "#a51221"}},
            "plots": {"pr": {"series": {"M": {"linestyle": ":"}}, "grid": False}},
        }
        look = resolve("pr", config)
        self.assertEqual(
            look.series(["M"])["M"], {"marker": "s", "color": "#e02673", "linestyle": ":"}
        )
        self.assertFalse(look.spec["grid"])
        self.assertTrue(resolve("roc", config).spec["grid"])
        mono = resolve("pr", look.spec, palette="mono", theme="paper")
        self.assertEqual(mono.colors, PRESETS["palettes"]["mono"])
        self.assertEqual(mono.spec["font"], "Times New Roman")
        self.assertEqual(mono.series(["M"])["M"]["marker"], "s")
        self.assertEqual(mono.roles()["minority"][1], mono.colors[1])
        self.assertNotEqual(mono.series(["M"])["M"]["color"], "#e02673")

    def test_order_stable_series(self) -> None:
        """Reordering CSV rows must not exchange two labels' visual identities."""
        look = resolve("pr")
        self.assertEqual(look.series(["A", "B"]), look.series(["B", "A"]))

    def test_invalid_configuration(self) -> None:
        """Reject unrecognized controls and invalid visual encodings."""
        for bad in (
            {"palette": "typo"},
            {"dpi": True},
            {"colors": ["#000000", "red"]},
            {"threshold": 0.9},
            {"series": {"M": {"marker": "?"}}},
            {"roles": {"typo": {"color": "#eeeeee"}}},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                resolve("pr", bad)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "style.json"
            for invalid in ('{"plots":{"misspelled":{}}}', '{"dpi":100,"dpi":300}'):
                path.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_style(path, pf.PLOTS)

    def test_render_round_trip(self) -> None:
        """Replay one figure's saved appearance without modifying the caller's state."""
        existing = plt.figure()
        original = plt.rcParams["font.size"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "scores.csv"
            self.data["pr"].to_csv(source, index=False)
            config = {"theme": "talk", "series": {"Model A": {"color": "#ad293f"}}}
            for name in ("first", "second", "print"):
                look = resolve("pr", config, palette="mono" if name == "print" else None)
                pf.render(
                    "pr", source, folder / name, "demo", demo=True, formats=("svg",), look=look
                )
                config = read_style(folder / name / "style.json", pf.PLOTS)
                svg = (folder / name / "pr.svg").read_text(encoding="utf-8")
                self.assertEqual("#ad293f" in svg, name != "print")
                self.assertTrue(plt.fignum_exists(existing.number))
                self.assertEqual(plt.rcParams["font.size"], original)
            first, second, printed = [
                json.loads((folder / p / "audit.json").read_text(encoding="utf-8"))
                for p in ("first", "second", "print")
            ]
            self.assertEqual(first, second)
            self.assertEqual(first["statistics"], printed["statistics"])
            self.assertNotEqual(first["appearance"], printed["appearance"])

    def test_all_families_restyle_without_numeric_drift(self) -> None:
        """Exercise all gallery recipes, comparing numerical diagnostics only."""
        for kind, frame in self.data.items():
            outputs = []
            with self.subTest(kind=kind):
                for palette in ("classic", "mono"):
                    look = resolve(kind, theme="compact", palette=palette)
                    fig, _, info = pf.PLOTS[kind](frame, kind, REFERENCES.get(kind, ""), look)
                    outputs.append(info)
                    plt.close(fig)
                self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
