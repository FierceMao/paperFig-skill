"""Independent numerical checks for the paper-specific plotting contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import catalogue
import figures
import gallery
from paperfig.atlas import load_atlas, select, validate_atlas
from paperfig.benchmark import strict_wins
from paperfig.data import load_csv
from paperfig.diagnostics import confidence_bins, count_curve, loss_curve
from paperfig.evaluation import cost_points, gain_segments
from paperfig.incremental import pu_risks
from paperfig.locality import coverage_curves
from paperfig.multilabel import cooccurrence, text_matrix
from paperfig.posthoc import rank_comparisons
from paperfig.recognition import effective_number
from paperfig.recommendation import popularity_groups, stage_divergence
from paperfig.resampling import difficulty_index, potential, undersample
from paperfig.self_paced import hardness_bins
from paperfig.sources import SOURCE_PLOTS
from paperfig.streams import fading_score, segment_recall
from paperfig.style import resolve


class SourceChecks(unittest.TestCase):
    """Avoid circular tests against the same implementation and its own demo."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build public fixtures once, then copy on mutation."""
        plt.switch_backend("Agg")
        cls.samples = gallery.examples()
        cls.atlas = load_atlas()

    def tearDown(self) -> None:
        """Close figures constructed before a malformed row was found."""
        plt.close("all")

    def plot(self, kind: str, data: pd.DataFrame | None = None, **config) -> tuple:
        """Run the same public dispatch path without costly file serialization."""
        frame = data if data is not None else self.samples[kind][0].copy()
        return figures.PLOTS[kind](
            frame, kind, gallery.REFERENCES.get(kind, ""), resolve(kind, config)
        )

    def test_bindings_and_duplicate_sources(self) -> None:
        """Reject unimplemented entries, unreferenced papers and schema mismatches."""
        validate_atlas(self.atlas, figures.PLOTS, SOURCE_PLOTS, self.samples)
        for fault in ("duplicate", "locator", "columns", "public_link", "orphan"):
            with self.subTest(fault=fault):
                atlas = deepcopy(self.atlas)
                if fault == "duplicate":
                    atlas["papers"]["duplicate"] = atlas["papers"]["smote"]
                elif fault == "locator":
                    atlas["styles"]["pr_gain"]["page"] = 0
                elif fault == "columns":
                    atlas["styles"]["pr_gain"]["fields"] = "truth"
                elif fault == "public_link":
                    atlas["papers"]["adg"]["kind"] = "manuscript"
                else:
                    atlas["papers"]["new"] = dict(
                        atlas["papers"]["adg"], title="new", url="https://example.org"
                    )
                with self.assertRaises(ValueError):
                    validate_atlas(atlas, figures.PLOTS, SOURCE_PLOTS, self.samples)

    def test_catalogue_matches_atlas(self) -> None:
        """Keep the human guide in sync with all runnable IDs and references."""
        current = figures.STYLE_FILE.with_name("catalogue.md").read_text(encoding="utf-8")
        self.assertEqual(catalogue.markdown(self.atlas), current)
        for key in self.atlas["papers"]:
            self.assertTrue(
                any(
                    s["mode"] != "adapted" and key == s["sources"][0][0]
                    for s in self.atlas["styles"].values()
                ),
                key,
            )

    def test_source_filters(self) -> None:
        """Do not count a workshop or private manuscript as a regular source."""
        self.assertEqual(set(select(self.atlas, mode="workshop")), {"stream_gmean"})
        published = select(self.atlas, mode="source")
        self.assertNotIn("stream_gmean", published)
        self.assertTrue(all(s["mode"] == "source" for s in published.values()))
        self.assertEqual(
            list(select(self.atlas, domain="图学习", query="ReNode")), ["topology_sweep"]
        )
        self.assertEqual(list(select(self.atlas, query="AdaptOD")), ["ood_adapt"])
        self.assertIn("label_error", select(self.atlas, domain="不平衡回归", query="ICML 2021"))
        with self.assertRaises(ValueError):
            select(self.atlas, only=["not_registered"])

    def test_recipe_explanation(self) -> None:
        """Keep adopted concepts distinct from reproducing a source panel."""
        page = gallery.describe_plot(self.atlas, "topology_sweep")
        self.assertIn("Fig. 5", page)
        self.assertIn("#page=16", page)
        self.assertIn("conflict weighted_f1", page)
        self.assertIn("约定", page)
        self.assertIn("https://doi.org/", gallery.describe_plot(self.atlas, "chre_samples"))
        self.assertIn("--reference Full", gallery.describe_plot(self.atlas, "ablation"))
        self.assertIn("adapted", gallery.describe_plot(self.atlas, "boundary"))

    def test_exact_paper_is_not_a_text_search(self) -> None:
        """A mention, a direct source and a secondary reference are distinct."""
        self.assertIn("query_noise", select(self.atlas, query="GALAXY"))
        plots = select(self.atlas, paper="GALAXY")
        self.assertEqual(set(plots), {"query_yield", "query_accuracy"})
        self.assertIn("samples", select(self.atlas, paper="smote", mode="adapted"))
        self.assertNotIn("samples", select(self.atlas, paper="smote", mode="source"))
        self.assertIn("chre_samples", select(self.atlas, paper="chre", mode="source"))
        with self.assertRaisesRegex(ValueError, "Unknown paper"):
            select(self.atlas, paper="not_a_paper")
        with self.assertRaisesRegex(ValueError, "No matching"):
            select(self.atlas, paper="smote", domain="图学习")

    def test_filtered_html_roundtrip(self) -> None:
        """Build one real downloadable card with CSV, preview, links and audit."""
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "subset"
            gallery.build(out, only=["smote_recall"], style=None)
            html = (out / "index.html").read_text(encoding="utf-8")
            self.assertEqual(html.count("<article "), 1)
            self.assertIn('data-mode="source"', html)
            self.assertIn('data-papers="smote"', html)
            self.assertIn('option value="smote"', html)
            self.assertNotIn('option value="adg"', html)
            self.assertIn("1 篇公开论文", html)
            self.assertNotIn("份本地稿", html)
            self.assertNotIn('value="manuscript"', html)
            self.assertIn("#page=11", html)
            self.assertNotIn("@@", html)
            self.assertTrue((out / "smote_recall" / "preview.png").is_file())
            record = json.loads((out / "smote_recall" / "audit.json").read_text(encoding="utf-8"))
            self.assertTrue(record["demo"])
            self.assertEqual(record["palette_mode"], "source")
            with self.assertRaisesRegex(ValueError, "demo"):
                load_csv(out / "smote_recall.csv", "smote_recall", False)

    def test_resume_skips_finished_plots_and_preserves_edits(self) -> None:
        """Interrupt a two-plot run and verify resumption protects finished files."""
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(gallery, "examples", return_value=self.samples),
        ):
            out = Path(temp) / "partial"
            only = ["query_yield", "hardness_bins"]
            first, second = select(self.atlas, only=only)
            real_render = gallery.render

            def interrupt(kind: str, *args, **kwargs) -> None:
                if kind == second:
                    raise InterruptedError("stop before the second plot")
                real_render(kind, *args, **kwargs)

            with patch.object(gallery, "render", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    gallery.build(out, only=only)
            existing = out / first / f"{first}.pdf"
            timestamp = existing.stat().st_mtime_ns
            self.assertFalse((out / "index.html").exists())
            with self.assertRaisesRegex(ValueError, "configuration"):
                gallery.build(out, only=only, palette="mono", resume=True)
            with patch.object(gallery, "render", wraps=real_render) as render:
                gallery.build(out, only=only, resume=True)
                self.assertEqual([c.args[0] for c in render.call_args_list], [second])
            self.assertEqual(existing.stat().st_mtime_ns, timestamp)
            with patch.object(gallery, "render", side_effect=AssertionError("unexpected redraw")):
                gallery.build(out, only=only, resume=True)
            (out / first / "preview.png").unlink()
            gallery.build(out, only=only, resume=True)
            self.assertTrue((out / first / "preview.png").is_file())
            self.assertEqual(existing.stat().st_mtime_ns, timestamp)
            caption = out / second / "caption.md"
            caption.write_text("edited", encoding="utf-8")
            (out / first / "preview.png").unlink()
            with self.assertRaisesRegex(ValueError, "Modified or untracked"):
                gallery.build(out, only=only, resume=True)
            self.assertFalse((out / first / "preview.png").exists())
            self.assertEqual(caption.read_text(encoding="utf-8"), "edited")

    def test_resume_requires_matching_gallery_and_valid_paths(self) -> None:
        """An unrelated directory or a forged relative path must not be adopted."""
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(gallery, "examples", return_value=self.samples),
        ):
            out = Path(temp)
            with self.assertRaisesRegex(ValueError, "manifest"):
                gallery.build(out, only=["pr"], resume=True)
            with self.assertRaisesRegex(ValueError, "inspection"):
                gallery.build(None, resume=True, list_only=True)
            subset = out / "selected"
            gallery.build(subset, only=["pr"])
            with self.assertRaisesRegex(ValueError, "new output"):
                gallery.build(subset, only=["pr"])
            path = subset / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["files"]["../user.csv"] = "untrusted"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid file list"):
                gallery.build(subset, only=["pr"], resume=True)

    def test_common_fold_and_training_split(self) -> None:
        """The unaltered baseline is paired; test rows are not resampling inputs."""
        d = self.samples["smote_tree"][0].copy()
        d.loc[d.index[0], "nodes"] += 1
        with self.assertRaisesRegex(ValueError, "varies"):
            self.plot("smote_tree", d)
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "points.csv"
            self.samples["sampler_panels"][0].assign(split="test").to_csv(file, index=False)
            with self.assertRaisesRegex(ValueError, "training"):
                load_csv(file, "sampler_panels", False)

    def test_published_atlas_is_public_only(self) -> None:
        """Keep local projects out of the distributed source and demo registries."""
        self.assertTrue(all(p["url"] for p in self.atlas["papers"].values()))
        self.assertTrue(all(s["mode"] != "manuscript" for s in self.atlas["styles"].values()))
        self.assertLessEqual(gallery.REFERENCES.keys(), self.atlas["styles"].keys())
        self.assertEqual(self.samples.keys(), self.atlas["styles"].keys())
        with self.assertRaisesRegex(ValueError, "No matching"):
            select(self.atlas, mode="manuscript")

    def test_rbu_after_each_removal(self) -> None:
        """Recompute all scores in a tiny reference loop, not a one-shot ranking."""
        xy = np.array([[0, 0], [0.2, 0], [0.45, 0.9], [0.51, 0.7], [1, 0.3], [1, 1], [3, 1]], float)
        majority = np.arange(len(xy)) < 5
        signs = np.where(majority, 1.0, -1.0)
        active = list(range(len(xy)))
        removed = []
        for _ in range(3):
            candidates = [k for k in active if majority[k]]
            scores = [
                sum(
                    signs[j] * np.exp(-(np.linalg.norm(xy[i] - xy[j]) ** 2) / 0.8**2)
                    for j in active
                )
                for i in candidates
            ]
            worst = candidates[int(np.argmax(scores))]
            removed.append(worst)
            active.remove(worst)
        self.assertEqual(undersample(xy, majority, 0.8), removed)
        self.assertAlmostEqual(potential(xy[:1], xy[:1], np.array([True]), 0.8)[0], 1.0)

    def test_difficulty_excludes_identical_self(self) -> None:
        """Coincident non-self neighbors must remain, while self must not."""
        xy = np.zeros((6, 2))
        value, counts = difficulty_index(xy, np.array([False, False, True, True, True, True]))
        self.assertEqual(counts, [4, 4])
        self.assertAlmostEqual(value, 0.8)

    def test_posthoc_table6(self) -> None:
        """Demsar, JMLR 2006, Table 6 and Fig. 1: use ranks, not rounded AUC."""
        ranks = np.array(
            [
                [4, 3, 2, 1],
                [1, 2, 3, 4],
                [4, 1, 2, 3],
                [4, 1, 3, 2],
                [4, 2, 3, 1],
                [1, 2.5, 4, 2.5],
                [3, 2, 4, 1],
                [2.5, 2.5, 4, 1],
                [4, 3, 2, 1],
                [2.5] * 4,
                [4, 2.5, 1, 2.5],
                [3, 2, 4, 1],
                [4, 1, 2, 3],
                [3, 1, 4, 2],
            ]
        )
        frame = (
            pd.DataFrame(ranks, columns=list("ABCD"))
            .rename_axis("dataset")
            .reset_index()
            .melt(id_vars="dataset", var_name="method", value_name="rank")
        )
        info = rank_comparisons(frame, "A")
        np.testing.assert_allclose(
            [info["ranks"][m] for m in "ABCD"], [3.143, 2, 2.893, 1.964], atol=0.0005
        )
        self.assertEqual(info["bonferroni_dunn"]["outside"], ["D"])
        self.assertAlmostEqual(info["nemenyi"]["cd"], 1.12, delta=0.006)
        self.assertAlmostEqual(info["bonferroni_dunn"]["cd"], 1.16, delta=0.01)
        frame.loc[0, "rank"] = 5
        with self.assertRaisesRegex(ValueError, "ranks"):
            rank_comparisons(frame, "A")

    def test_private_source_uses_its_own_local_label(self) -> None:
        """Custom local cards must not be attributed to any fixed paper or URL."""
        item = dict(
            self.atlas["styles"]["chre_samples"], mode="manuscript", sources=[["draft", "Fig. 1"]]
        )
        draft = {
            "author": "Local A",
            "title": "Working example",
            "venue": "Draft",
            "check": "Local test",
            "kind": "manuscript",
            "year": None,
            "url": None,
        }
        example = {"papers": {"draft": draft}, "styles": {"example": item}}
        self.assertEqual(list(select(example, mode="manuscript")), ["example"])
        self.assertNotIn("https://", gallery.describe_plot(example, "example"))
        self.assertIn("Local A", catalogue.markdown(example))
        card = gallery.card("example", item, example["papers"], 1, "style.json")
        self.assertIn("Local A", card)
        self.assertNotIn("https://", card)

    def test_climb_reference_crossing(self) -> None:
        """The two dashed lines must intersect at a nonzero baseline runtime."""
        fig, _, stats = self.plot("climb_runtime")
        for j, ax in enumerate(fig.axes):
            baseline = stats[str(j)]["means"]["Base"]
            self.assertGreater(baseline["seconds"], 0)
            np.testing.assert_allclose(ax.lines[0].get_ydata(), baseline["auprc"])
            np.testing.assert_allclose(ax.lines[1].get_xdata(), baseline["seconds"])

    def test_win_denominator_keeps_ties(self) -> None:
        """Two equal scores count as neither a victory nor a removed dataset."""
        table = pd.DataFrame({"a": [0.4, 0.8, 0.1, 0.2], "b": [0.4, 0.5, 0.1, 0.7]})
        np.testing.assert_allclose(strict_wins(table), [[0, 0.25], [0.25, 0]])

    def test_confidence_empty_bins_and_boundaries(self) -> None:
        """Right endpoint belongs to the current bin, empty bins stay undefined."""
        data = confidence_bins(np.array([0.25, 0.75, 1]), np.array([0, 1, 1]), 4)
        self.assertEqual(data["count"], [1, 0, 1, 1])
        self.assertIsNone(data["accuracy"][1])
        self.assertAlmostEqual(data["ece"], 1 / 6)

    def test_focal_share_not_empirical_cdf(self) -> None:
        """At gamma zero the two loss contributions are in a 1:2 ratio."""
        _, shares = loss_curve(np.array([0.25, 0.5]), 0)
        np.testing.assert_allclose(shares, [0, 1 / 3, 1])
        with self.assertRaises(ValueError):
            loss_curve(np.ones(2), 2)

    def test_ties_in_pr_and_count_space_gain(self) -> None:
        """A tied block must not exploit its internal truth order."""
        score = np.array([1.0, 1.0, 1.0, 0.0])
        for y in ([1, 0, 1, 0], [0, 1, 1, 0]):
            fpr, tpr, recall, precision = count_curve(np.array(y), score)
            np.testing.assert_allclose(fpr, [0, 0.5, 1])
            np.testing.assert_allclose(tpr, [0, 1, 1])
            np.testing.assert_allclose(recall, [0, 0.5, 1, 1])
            np.testing.assert_allclose(precision, [2 / 3, 2 / 3, 2 / 3, 0.5])
        edges = gain_segments(np.array([0, 2, 2]), np.array([0, 0, 2]), 2, 2)
        np.testing.assert_allclose(edges, [[[0, 1], [1, 1]], [[1, 1], [1, 0]]])

    def test_cost_interpretation(self) -> None:
        """PCF includes the class prior and both misclassification costs."""
        rows = [("d", "m", 0.2, n, 1, 0.4, 0.1) for n in (1, 4)]
        d = pd.DataFrame(rows, columns="dataset method prior cost_fn cost_fp fnr fpr".split())
        scores = cost_points(d)
        np.testing.assert_allclose(scores.pcf, [0.2, 0.5])
        np.testing.assert_allclose(scores.normalized, [0.16, 0.25])
        with self.assertRaises(ValueError):
            cost_points(d.assign(fpr=1.001))

    def test_geometric_series(self) -> None:
        """Compare effective number with explicit summation near the beta=1 limit."""
        for b in (0.9, 0.9999999, 1):
            n = np.array([1, 2, 15, 1024])
            expected = [sum(b**i for i in range(k)) for k in n]
            np.testing.assert_allclose(effective_number(n, b), expected, rtol=1e-12)

    def test_asymmetric_label_sampling(self) -> None:
        """In this dataset all B instances contain A, not the reverse."""
        d = pd.DataFrame({"id": ["x", "x", "y"], "label": ["A", "B", "A"]})
        info = cooccurrence(d)
        np.testing.assert_allclose(info["probability"], [[1, 0.5], [1, 1]])
        np.testing.assert_allclose(info["expected_occurrences"], [2, 1.5])
        np.testing.assert_allclose(info["variance"], [0.25, 0])
        with self.assertRaises(ValueError):
            cooccurrence(pd.concat([d, d.iloc[:1]]))

    def test_soft_class_columns(self) -> None:
        """No threshold or argmax may replace mean pseudo-label probabilities."""
        rows = [
            (stage, i, truth, label, p)
            for stage in ("Pruned", "Unpruned", "Original")
            for i, (truth, v) in enumerate([("A", 0.8), ("A", 0.6), ("B", 0.2)])
            for label, p in [("A", v), ("B", 1 - v)]
        ]
        d = pd.DataFrame(rows, columns="stage id truth label probability".split())
        _, _, report = self.plot("soft_pseudo", d)
        self.assertEqual(list(report["matrices"]), ["Original", "Unpruned", "Pruned"])
        np.testing.assert_allclose(report["matrices"]["Original"], [[0.7, 0.2], [0.3, 0.8]])
        d.loc[0, "probability"] = 0.5
        with self.assertRaisesRegex(ValueError, "sum to one"):
            self.plot("soft_pseudo", d)

    def test_hard_test_confusion_rows(self) -> None:
        """Unlike soft columns, ACR confusion is normalized along true test rows."""
        rows = [
            (s, m, i, t, p)
            for s in ("uniform", "reversed")
            for m in "AB"
            for i, (t, p) in enumerate([("0", "0"), ("0", "1"), ("1", "1")])
        ]
        d = pd.DataFrame(rows, columns="setting method id truth prediction".split())
        _, _, report = self.plot("ssl_test", d)
        np.testing.assert_allclose(
            report["matrices"]["uniform"]["A"]["normalized"], [[0.5, 0.5], [0, 1]]
        )
        d.loc[0, "truth"] = "1"
        with self.assertRaisesRegex(ValueError, "truth"):
            self.plot("ssl_test", d)

    def test_gradient_ratio_is_cumulative(self) -> None:
        """Sum interval magnitudes before dividing; never average ratios."""
        d = self.samples["gradient_ratio"][0].copy()
        d["pos_abs"] = np.where(d.step == 5000, 1.0, 9.0)
        d["neg_abs"] = np.where(d.step == 5000, 2.0, 8.0)
        _, _, report = self.plot("gradient_ratio", d)
        for method, ratios in report["ratios"]["10000"].items():
            with self.subTest(method=method):
                np.testing.assert_allclose(ratios, 1)
        with self.assertRaisesRegex(ValueError, "Zero cumulative"):
            self.plot("gradient_ratio", d.assign(neg_abs=0))

    def test_imbalance_bins_and_signed_gains(self) -> None:
        """Zero-shot is separate from 1..19; exactly 20 and 100 are medium."""
        d = pd.DataFrame(
            {
                "class": list("ABCDEF"),
                "train_n": [0, 1, 19, 20, 100, 101],
                "base_f1": 0.7,
                "method_f1": 0.6,
            }
        )
        _, _, report = self.plot("open_gain", d)
        self.assertEqual(
            report["group_size"], {"Many shot": 1, "Med. shot": 2, "Low shot": 2, "Open set": 1}
        )
        np.testing.assert_allclose(report["gain"], -0.1)

    def test_prior_direction_and_count(self) -> None:
        """A reversed prior is not a duplicated positive imbalance ratio."""
        d = self.samples["prior_path"][0].copy()
        _, _, report = self.plot("prior_path", d)
        self.assertEqual(len(report["directional_ratios"]), 11)
        self.assertEqual(report["directional_ratios"][-1], 0.01)
        with self.assertRaises(ValueError):
            self.plot(
                "prior_path",
                d.assign(ratio_num=d[["ratio_num", "ratio_den"]].max(axis=1), ratio_den=1),
            )

    def test_kmm_timeout_and_intervals(self) -> None:
        """Do not silently fill a missing KMM endpoint or draw impossible intervals."""
        d = self.samples["label_shift"][0]
        _, _, report = self.plot("label_shift", d, band_alpha=1)
        self.assertEqual(report["1.0 mse"]["KMM"][-1]["n"], 8000)
        with self.assertRaisesRegex(ValueError, "grid"):
            self.plot("label_shift", d[~((d.method == "KMM") & (d.n == 8000))])
        with self.assertRaisesRegex(ValueError, "Interval"):
            self.plot("label_shift", d.assign(low=d.high + 1))

    def test_zero_composition_is_undefined(self) -> None:
        """The cosine angle of a zero count vector has no meaningful value."""
        with self.assertRaisesRegex(ValueError, "zero"):
            self.plot("federated_mix", self.samples["federated_mix"][0].assign(estimate=0))

    def test_group_error_and_micro_accuracy(self) -> None:
        """Large unequal group sizes distinguish pooled, macro and worst error."""
        rows = [
            ("D", "width", size, phase, g, e, n)
            for phase in ("train", "test")
            for size in (1, 10)
            for g, e, n in [("A", 0, 90), ("B", 8, 10)]
        ]
        _, _, report = self.plot(
            "worst_group",
            pd.DataFrame(rows, columns="dataset dimension size phase group errors total".split()),
        )
        np.testing.assert_allclose(report["D"]["test"]["worst"], 0.8)
        np.testing.assert_allclose(report["D"]["test"]["mean"], 0.08)
        rows = [
            (ds, m, g, c, n)
            for ds in ("D1", "D2")
            for m in "ABC"
            for g, c, n in [("a", 90, 90), ("b", 2, 10)]
        ]
        _, _, report = self.plot(
            "class_accuracy",
            pd.DataFrame(rows, columns="dataset method class correct total".split()),
        )
        self.assertAlmostEqual(report["D1"]["A"]["overall_pct"], 92.0)

    def test_known_anomalies_not_contamination(self) -> None:
        """An unsupervised reference stays at zero labeled anomalies."""
        d = self.samples["anomaly_labels"][0].copy()
        reference = d.regime.eq("none")
        d.loc[reference, "labeled"] = 0.01
        with self.assertRaisesRegex(ValueError, "reference"):
            self.plot("anomaly_labels", d)

    def test_stream_reset_and_real_zero(self) -> None:
        """The observation at the boundary is retained in the preceding segment."""
        result, support = segment_recall(
            np.array([1, 1, 0, 1, 1]), np.array([1, 0, 0, 1, 0]), 1, (2, 4)
        )
        np.testing.assert_allclose(result, [1, 0.5, 0, 1, 0])
        np.testing.assert_array_equal(support, [1, 2, 0, 1, 1])
        data = self.samples["stream_gmean"][0].copy()
        data.loc[data.step == 70000, "recall"] = 0
        _, _, stats = self.plot("stream_gmean", data)
        self.assertTrue(
            all(m["70000"] == 0 for methods in stats.values() for m in methods.values())
        )

    def test_regression_rejects_unpaired_and_degenerate(self) -> None:
        """Balanced target bins and the test pair index are part of the protocol."""
        d = self.samples["label_error"][0].copy()
        d.loc[0, "continuous_n"] += 1
        with self.assertRaisesRegex(ValueError, "balanced"):
            self.plot("label_error", d)
        s = self.samples["target_surface"][0]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("target_surface", s.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            self.plot("target_surface", s.assign(y2=s.y1))

    def test_rule_coverage_denominators(self) -> None:
        """The share of test errors and the covered subset's error rate differ."""
        rows = [
            (repeat, k, c, n, e)
            for repeat in range(5)
            for k, c, n, e in [("a", 2, 10, 4), ("b", 20, 90, 6)]
        ]
        info = coverage_curves(
            pd.DataFrame(rows, columns="repeat rule train_correct test_n errors".split())
        )
        self.assertIsNone(info["rate_pct"][0])
        np.testing.assert_allclose(info["case_pct"], [0, 10, 100])
        np.testing.assert_allclose(info["error_pct"], [0, 40, 100])
        np.testing.assert_allclose(info["rate_pct"][1:], [40, 10])

    def test_pu_only_truncates_the_negative_term(self) -> None:
        """Use each model's moments. nnPU is not max(0, total uPU risk)."""
        d = self.samples["pu_risk"][0].assign(
            pos_pos=0.2,
            pos_neg=0.8,
            unl_neg=0.1,
            neg_neg=0.6,
            test_pos=0.2,
            test_neg=0.4,
            prior=0.5,
        )
        result = pu_risks(d)
        for name, value in (("PN", 0.4), ("uPU", -0.2), ("nnPU", 0.1)):
            np.testing.assert_allclose(result[result.learner == name].train, value)
        np.testing.assert_allclose(result.test, 0.3)

    def test_incremental_unseen_class(self) -> None:
        """Changing the ID of an old class must not masquerade as retention."""
        d = self.samples["incremental"][0].copy()
        d.loc[(d.seen == 55) & (d["class"] == 0), "class"] = 103
        with self.assertRaisesRegex(ValueError, "nested"):
            self.plot("incremental", d)

    def test_no_inferred_fid_and_grid_alignment(self) -> None:
        """FID is an external feature measurement; diffusion requires a full grid."""
        d = self.samples["generated_mix"][0].copy()
        d.loc[d.series == "G1", "fid"] = np.nan
        with self.assertRaisesRegex(ValueError, "FID"):
            self.plot("generated_mix", d)
        g = self.samples["diffusion_field"][0]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("diffusion_field", g.iloc[1:])

    def test_balanced_validation_not_automatic(self) -> None:
        """Do not convert an imbalanced external test result into the paper's protocol."""
        d = self.samples["am_risk"][0]
        with self.assertRaisesRegex(ValueError, "balanced"):
            self.plot("am_risk", d.assign(tp=d.tp + 1))

    def test_budget_endpoint_and_context(self) -> None:
        """Different methods need not be interpolated to a common last point."""
        d = self.samples["mesa_budget"][0]
        _, _, data = self.plot("mesa_budget", d)
        self.assertNotEqual(data["D1"]["Meta"]["instances"][-1], data["D1"]["Bag"]["instances"][-1])
        with self.assertRaises(ValueError):
            self.plot("mesa_budget", d.iloc[:-1])

    def test_conflict_ranks_and_method_pairing(self) -> None:
        """Avoid ranking by accuracy and reject inconsistent conflict scores."""
        d = self.samples["topology_sweep"][0].copy()
        d["conflict"] = d.partition.str[1:].astype(int)
        d["weighted_f1"] = 1 - d.conflict / 100
        _, _, stats = self.plot("topology_sweep", d.sample(frac=1, random_state=2))
        graph = stats["graphs"]["CORA"]
        self.assertEqual(graph["selected"]["Middle"]["partitions"], ["p48", "p49", "p50"])
        np.testing.assert_allclose(graph["weighted_f1_pct"]["GCN"]["mean"], [2, 51, 99])
        d.loc[0, "conflict"] = 30
        with self.assertRaisesRegex(ValueError, "varies"):
            self.plot("topology_sweep", d)

    def test_margin_standard_error(self) -> None:
        """A standard error is not a standard deviation."""
        d = self.samples["graph_margin"][0].copy()
        d["f1"] = d.repeat / 10
        fig, _, stats = self.plot("graph_margin", d)
        result = stats["graphs"]["Cora-GCN"]["scores_pct"]["TAM"]
        self.assertAlmostEqual(result["se"][1], np.sqrt(8250 / 9 / 10))
        self.assertIn("ρ=10", fig.axes[0].get_xlabel())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("graph_margin", d.iloc[1:])

    def test_ood_counts_not_conditional_rates(self) -> None:
        """The two types of errors use different keys, even with zero false accepts."""
        d = self.samples["ood_errors"][0].copy()
        d["ood_accepted"] = 0
        d["id_rejected"] = 2 * d.train_n
        _, _, stats = self.plot("ood_errors", d)
        self.assertEqual(stats["counts"]["OE"]["ood_accepted"], [0] * 10)
        self.assertEqual(stats["counts"]["OE"]["id_rejected"], [2 * v for v in stats["train_n"]])
        with self.assertRaisesRegex(ValueError, "varies"):
            d.loc[0, "train_n"] += 1
            self.plot("ood_errors", d)

    def test_ood_mean_has_six_separate_units(self) -> None:
        """A missing benchmark must not change the denominator of a mixture."""
        d = self.samples["ood_adapt"][0].copy()
        d["auc"] = np.where(d.ood_set == "S2", 0.6, 0.9)
        _, _, stats = self.plot("ood_adapt", d)
        np.testing.assert_allclose(stats["auc_pct"]["AUTO"], 85)
        with self.assertRaisesRegex(ValueError, "six"):
            self.plot("ood_adapt", d[d.ood_set != "S2"])

    def test_popularity_mass_and_collapsed_middle(self) -> None:
        """An item can account for both cut points; tied counts are auditable."""
        d = pd.DataFrame(
            {
                "dataset": ["X"] * 4 + ["Y"] * 4,
                "item": list("dbacdbac"),
                "ratings": [1, 1, 15, 2, 10, 10, 10, 10],
            }
        )
        _, _, stats = self.plot("popularity", d)
        self.assertEqual(stats["datasets"]["X"]["group_sizes"], [1, 0, 3])
        self.assertEqual(stats["datasets"]["Y"]["rank_at_50_75"], [2, 3])
        self.assertEqual(stats["datasets"]["Y"]["ties_at_cut"], [True, True])

    def test_age_cosines_thresholds_and_zero_norm(self) -> None:
        """Compare vectors by feature ID and keep positive and negative cosines."""
        d = pd.DataFrame(
            {
                "age": [1, 1, 30, 30, 72, 72, 100, 100],
                "train_n": [19, 19, 101, 101, 100, 100, 20, 20],
                "component": list("abababba"),
                "mean": [0, 1, 1, 0, -1, 0, 0, 1],
                "variance": [1, 2] * 4,
            }
        )
        _, _, stats = self.plot("feature_cosine", d)
        np.testing.assert_allclose(stats["mean_cosine"], [0, 1, -1, 1])
        self.assertEqual(stats["region"], ["Few-shot", "Many-shot", "Medium-shot", "Medium-shot"])
        d.loc[d.age == 1, "variance"] = 0
        with self.assertRaisesRegex(ValueError, "Undefined cosine"):
            self.plot("feature_cosine", d)

    def test_client_partitions_conserve_labels(self) -> None:
        """Explicit zero cells are observations; missing rows cannot replace them."""
        d = self.samples["client_counts"][0].copy()
        _, _, rec = self.plot("client_counts", d)
        self.assertEqual(rec["class_totals"], [5000] * 10)
        self.assertEqual(np.sum(rec["counts"]["quantity"], axis=1).tolist(), [10000] * 5)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("client_counts", d[d["count"] > 0])
        d.loc[0, "count"] += 1
        with self.assertRaisesRegex(ValueError, "same nonempty"):
            self.plot("client_counts", d)

    def test_local_macro_and_global_are_different(self) -> None:
        """Mean of 1/1 and 0/9 equals 50%, not the pooled 10%."""
        rows = [
            (stage, m, c, k, h, n)
            for m in ("A", "B")
            for k in ("0", "1")
            for stage, c, h, n in (
                ("before", "X", 1, 1),
                ("before", "Y", 0, 9),
                ("after", "global", 6, 10),
            )
        ]
        d = pd.DataFrame(rows, columns="stage method client label correct test_n".split())
        _, _, rec = self.plot("aggregate_accuracy", d)
        self.assertEqual(rec["before"]["A"], [50, 50])
        self.assertEqual(rec["after"]["A"], [60, 60])
        with self.assertRaisesRegex(ValueError, "global"):
            self.plot("aggregate_accuracy", d.replace({"client": {"global": "X"}}))
        with self.assertRaisesRegex(ValueError, "test_n varies"):
            d.loc[0, "test_n"] = 5
            self.plot("aggregate_accuracy", d)

    def test_group_worst_identity_and_time_alignment(self) -> None:
        """Do not replace the pointwise minimum by a fixed group or clip a drop."""
        for kind in ("group_penalty", "group_adjustment"):
            d = self.samples[kind][0].copy()
            names = d.group.unique()
            a = d.partition.eq("validation") & d.step.eq(1)
            b = d.partition.eq("validation") & d.step.eq(2)
            d.loc[a | b, "correct"] = d.loc[a | b, "support"]
            d.loc[(a & d.group.eq(names[0])) | (b & d.group.eq(names[1])), "correct"] = 0
            fig, _, stats = self.plot(kind, d)
            first = next(iter(stats["accuracy"].values()))["validation"]
            self.assertEqual(first["worst"][:2], [0, 0])
            self.assertEqual(first["groups"][names[0]][:2], [0, 1])
            self.assertLessEqual(fig.axes[0].get_ylim()[0], 0)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.plot(kind, d.iloc[1:])
            with self.assertRaisesRegex(ValueError, "validation"):
                self.plot(kind, d.replace({"partition": {"validation": "test"}}))

    def test_pu_trials_are_evaluated_before_averaging(self) -> None:
        """The mean of five perfect and five zero F1 trials differs from pooled F1."""
        for kind in ("pu_f1", "pu_meta_f1"):
            d = self.samples[kind][0].copy()
            d["tp"] = np.where(d.trial < 5, 1000, 0)
            d["fn"] = 1000 - d.tp
            d["fp"] = np.where(d.trial < 5, 0, 5000)
            _, _, stats = self.plot(kind, d)
            first = next(iter(stats["positive"]["airplane"]["f1"].values()))
            np.testing.assert_allclose(first["mean"], 0.5)
            np.testing.assert_allclose(first["sd"], np.sqrt(2.5 / 9))
            with self.assertRaisesRegex(ValueError, "ten PU"):
                self.plot(kind, d[d.trial < 9])
            d.loc[0, "fp"] = 9500
            with self.assertRaisesRegex(ValueError, "confusion"):
                self.plot(kind, d)

    def test_error_concentration_sign_ties_and_folds(self) -> None:
        """Rank ties by size, keep vertical jumps and use separate denominators."""
        rows = [(i, k, k, n, e) for i in range(10) for k, n, e in [(4, 2, 2), (16, 8, 0)]]
        d = pd.DataFrame(rows, columns="fold rule train_correct test_n errors".split())
        for sizes, expected in [([4, 16], 100), ([16, 4], -100), ([4, 4], 0)]:
            d["train_correct"] = sizes * 10
            _, _, rec = self.plot("error_concentration", d)
            self.assertAlmostEqual(rec["ec_pct"], expected)
            if expected == 100:
                self.assertEqual(rec["cutoffs_pct"]["4"], [0, 100])
        with self.assertRaisesRegex(ValueError, "correct cases"):
            self.plot("error_concentration", d.assign(errors=0))
        with self.assertRaisesRegex(ValueError, "ten nonempty"):
            self.plot("disjunct_bins", d[d.fold < 9])

    def test_rule_histogram_empty_folds_and_boundary(self) -> None:
        """The interval 0–9 includes nine; ten starts a new bin."""
        rows = [(i, "A", 9, 10, 1) for i in range(10)] + [(1, "B", 10, 5, 2)]
        d = pd.DataFrame(rows, columns="fold rule train_correct test_n errors".split())
        _, _, rec = self.plot("disjunct_bins", d)
        self.assertEqual(rec["bin_left"], [0, 10])
        np.testing.assert_allclose(rec["mean_correct"], [9, 0.3])
        np.testing.assert_allclose(rec["mean_errors"], [1, 0.2])

    def test_pool_macro_accuracy_and_unreplicated_methods(self) -> None:
        """Correct only the first class, so a weighted pool score would be wrong."""
        d = self.samples["query_accuracy"][0].copy()
        d["correct"] = np.where(d.label == 0, d.support, 0)
        _, _, rec = self.plot("query_accuracy", d)
        for name, n in (("CIFAR-10", 3), ("CIFAR-100", 10), ("SVHN", 2)):
            panel = rec["panels"][name]
            np.testing.assert_allclose(panel["Random"]["mean"], 1 / n)
            np.testing.assert_allclose(panel["Random"]["se"], 0)
            self.assertIsNone(panel["BAIT"]["se"])
            self.assertEqual(panel["Random"]["n"], 4)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("query_accuracy", d.iloc[1:])
        with self.assertRaisesRegex(ValueError, "50 batches"):
            self.plot("query_accuracy", d[d.budget != 1000])

    def test_query_yield_records_raw_and_smoothed(self) -> None:
        """Fifty batches of ten yield 500 labels, but the trailing mean is 455."""
        d = self.samples["query_yield"][0].copy()
        d["added_in"] = 10
        _, _, rec = self.plot("query_yield", d.sample(frac=1, random_state=42))
        stats = rec["methods"]["Random"]
        self.assertEqual(stats["mean"][:2], [10, 15])
        self.assertEqual(stats["mean"][-1], 455)
        self.assertEqual(stats["raw_mean"][-1], 500)
        d.loc[0, "added_in"] = 101
        with self.assertRaisesRegex(ValueError, "100 in one batch"):
            self.plot("query_yield", d)

    def test_noisy_acquisitions_have_four_repeats_and_no_smoothing(self) -> None:
        """One run is perfect in the first batch only; its sample SE is 1/4."""
        d = self.samples["query_noise"][0].copy()
        d["correct"] = np.where((d.run == 0) & (d.budget == 100), d.support, 0)
        _, _, rec = self.plot("query_noise", d)
        self.assertIsNone(rec["moving_window"])
        for panel in rec["panels"].values():
            self.assertEqual(panel["BADGE"]["mean"][:2], [0.25, 0])
            self.assertEqual(panel["BADGE"]["se"][:2], [0.25, 0])
        with self.assertRaisesRegex(ValueError, "Expected 4"):
            self.plot("query_noise", d[d.run != 3])
        d.loc[0, "support"] += 1
        with self.assertRaisesRegex(ValueError, "support varies"):
            self.plot("query_noise", d)

    def test_tail_bins_rank_train_frequency_and_keep_ties(self) -> None:
        """Use common training counts, not method-specific recall, to order labels."""
        d = self.samples["query_tail"][0].copy()
        d["train_n"] = np.where(d.class_index == 999, 2, 1)
        d["correct"] = np.where((d.class_index < 99) | (d.class_index == 999), d.total, 0)
        _, _, rec = self.plot("query_tail", d.sample(frac=1, random_state=123))
        self.assertEqual(rec["class_order"], [999] + list(range(999)))
        for acc in rec["accuracy"].values():
            self.assertEqual(acc, [1] + [0] * 9)
        d.loc[0, "train_n"] += 1
        with self.assertRaisesRegex(ValueError, "train_n varies"):
            self.plot("query_tail", d)

    def test_hardness_boundaries_and_contribution(self) -> None:
        """A true zero, an internal breakpoint and one all have well-defined bins."""
        d = pd.DataFrame(
            {
                "id": list("abcd"),
                "hardness": [0, 0.1, 0.21, 1.0],
                "alpha0": [1, 1, 0, 0],
                "alpha01": [0, 1, 0, 1],
                "alpha_inf": [0, 0, 1, 1],
            }
        )
        rec = hardness_bins(d)
        self.assertEqual(rec["original"]["count"], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(rec["alpha0"]["contribution"], [0, 0.1] + [0] * 8)
        self.assertAlmostEqual(sum(rec["alpha_inf"]["contribution"]), 1.21)
        fig, _, _ = self.plot("hardness_bins", d)
        for dimension in (0, 1):
            self.assertEqual(len({ax.get_ylim() for ax in fig.axes[dimension::2]}), 1)
        with self.assertRaisesRegex(ValueError, "binary"):
            hardness_bins(d.assign(alpha0=[2, 0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "equal"):
            hardness_bins(d.assign(alpha01=[1, 1, 1, 0]))

    def test_covariance_is_the_only_varied_design_factor(self) -> None:
        """A change in class sizes would confound the overlap experiment."""
        d = self.samples["overlap_auc"][0].copy()
        _, _, rec = self.plot("overlap_auc", d)
        for name in ("SPE", "Cascade"):
            v = d.loc[(d["cov"] == 0.15) & d.method.eq(name), "aucprc"]
            np.testing.assert_array_equal(rec["aucprc"]["0.15"][name], v)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("overlap_auc", d.iloc[1:])
        d.loc[0, "majority_n"] += 1
        with self.assertRaisesRegex(ValueError, "counts and imbalance"):
            self.plot("overlap_auc", d)

    def test_subgroup_auroc_uses_draw_quantiles(self) -> None:
        """AUPRC is the objective on the right, never the observed y metric."""
        d = self.samples["metric_paths"][0].copy()
        d["auroc"] = d.draw / 20
        fig, _, rec = self.plot("metric_paths", d)
        self.assertTrue(all(ax.get_ylabel().startswith("AUROC") for ax in fig.axes))
        for panel in rec["panels"].values():
            np.testing.assert_allclose(panel["low"]["mean"], 0.475)
            np.testing.assert_allclose(panel["low"]["q05"], 0.0475)
            np.testing.assert_allclose(panel["low"]["q95"], 0.9025)
        with self.assertRaisesRegex(ValueError, "20 draws"):
            self.plot("metric_paths", d[d.draw != 0])

    def test_replay_logs_require_all_observations_and_fixed_memory(self) -> None:
        """Norm means use the same twelve observations per class in this fixture."""
        d = self.samples["replay_gradients"][0].copy()
        d["grad_l2"] = d.observation
        _, _, rec = self.plot("replay_gradients", d)
        self.assertEqual(rec["3"]["mean_grad_l2"], [5.5] * 15)
        self.assertEqual(rec["3"]["train_n"][:10], [20] * 10)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("replay_gradients", d.iloc[1:])
        d.loc[d.task.eq(2) & d.class_index.eq(1), "train_n"] = 19
        with self.assertRaisesRegex(ValueError, "20 exemplars"):
            self.plot("replay_gradients", d)

    def test_js_is_divergence_and_uses_the_reported_stage_pairs(self) -> None:
        """Two disjoint masses give one bit; the mixed stage separates JS from its root."""
        counts = np.array([[1, 0], [0, 2], [1, 1]] + [[1, 0]] * 6 + [[0, 3]])
        adjacent, origin = stage_divergence(counts)
        self.assertEqual(len(adjacent), 9)
        self.assertEqual(origin[0], 0)
        self.assertEqual(adjacent[0], 1)
        self.assertAlmostEqual(origin[2], 0.31127812445913283)
        self.assertEqual(origin[-1], 0)
        self.assertEqual(adjacent[-1], 1)
        counts[3] = 0
        with self.assertRaisesRegex(ValueError, "Empty time"):
            stage_divergence(counts)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("item_drift", self.samples["item_drift"][0].iloc[1:])

    def test_recommendation_groups_follow_mass_not_catalog_size(self) -> None:
        """One item per popular group, two per tail group, all with ten percent mass."""
        rows = [
            (
                dataset,
                m,
                f"i{k:02d}",
                2 if k < 5 else 1,
                (2 if k < 5 else 1) if m != "B" else 20 * int(k == 0),
            )
            for dataset in ("A", "B", "C")
            for m in ("A", "B", "C")
            for k in range(15)
        ]
        data = pd.DataFrame(rows, columns="dataset method item train_n recommended".split())
        _, _, stats = self.plot("recommendation_rate", data.sample(frac=1, random_state=96))
        for record in stats["datasets"].values():
            self.assertEqual(record["items_per_group"], [1] * 5 + [2] * 5)
            np.testing.assert_allclose(record["training_mass"], 0.1)
            self.assertAlmostEqual(record["sd"]["A"], 0)
            self.assertAlmostEqual(record["sd"]["B"], 0.3)
            self.assertAlmostEqual(sum(record["rates"]["B"]), 1)
        data.loc[0, "recommended"] += 1
        with self.assertRaisesRegex(ValueError, "budgets"):
            self.plot("recommendation_rate", data)

    def test_popularity_cuts_break_exact_ties_by_earlier_rank(self) -> None:
        """With fifteen equal items the third target is equidistant from 4 and 5."""
        equal = pd.DataFrame({"item": [f"i{i:02d}" for i in range(15)], "train_n": 1})
        groups, report = popularity_groups(equal.sample(frac=1, random_state=41))
        self.assertEqual(report["cut_ranks"], [1, 3, 4, 6, 7, 9, 10, 12, 13])
        self.assertTrue(all(report["ties_at_cut"]))
        self.assertEqual(groups["i00"], 0)
        self.assertEqual(groups["i01"], 1)

    def test_text_transform_tracks_real_probabilities_without_redefining_them(self) -> None:
        """A conditional probability of 1/16 should map to 1/2 in Appendix Fig. 3."""
        data = pd.DataFrame({"dataset": "T", "id": [*range(16), 0], "label": ["A"] * 16 + ["B"]})
        raw, _, reference = self.plot("text_cooccurrence", data)
        log, note, audit = self.plot("text_cooccurrence", data.assign(encoding="log_root4"))
        self.assertEqual(raw.axes[0].get_yscale(), "linear")
        self.assertEqual(log.axes[0].get_yscale(), "log")
        self.assertEqual(audit["T"]["probability"], reference["T"]["probability"])
        self.assertIn("四次方根", note)
        self.assertEqual(raw.axes[1].images[0].get_array()[0, 1], 1 / 16)
        self.assertEqual(log.axes[1].images[0].get_array()[0, 1], 0.5)
        self.assertEqual(log.axes[1].images[0].get_array()[1, 0], 1.0)
        log.canvas.draw()
        for x in (0, 1):
            self.assertAlmostEqual(
                log.axes[0].transData.transform((x, 1))[0],
                log.axes[1].transData.transform((x, 1))[0],
                places=4,
            )
        with self.assertRaisesRegex(ValueError, "encoding"):
            self.plot("text_cooccurrence", data.assign(encoding="automatic"))
        with self.assertRaisesRegex(ValueError, "varies"):
            self.plot("text_cooccurrence", data.assign(encoding=["linear"] * 16 + ["log_root4"]))

    def test_pooled_color_means_include_zeros_and_apply_root_first(self) -> None:
        """Use an independent dense matrix including empty cross-pairs and unequal bins."""
        data = pd.DataFrame({"id": [0, 0, 1, 2, 3, 4, 4, 5], "label": list("abaaaecd")})
        pixels, audit = text_matrix(data, "log_root4", max_cells=2)
        raw = np.array(
            [
                [1, 0.25, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 0, 0, 1],
            ]
        )
        self.assertEqual(audit["labels"], list("abecd"))
        self.assertEqual(audit["bin_edges"], [0, 3, 5])
        intervals = (slice(0, 3), slice(3, 5))
        for i, rows in enumerate(intervals):
            for j, cols in enumerate(intervals):
                block = raw[rows, cols]
                self.assertAlmostEqual(audit["block_mean_probability"][i][j], block.mean())
                self.assertAlmostEqual(pixels[i, j], (block**0.25).mean())
        self.assertNotAlmostEqual(pixels[0, 0], raw[:3, :3].mean() ** 0.25)

    def test_item_overlap_is_a_mean_of_set_ratios(self) -> None:
        """One user has identical lists; the other shares five of ten items."""
        rows = [
            (u, m, k, k + int(u == "second" and m == "partial") * 5)
            for m in ("ItemPop", "same", "partial")
            for u in ("first", "second")
            for k in range(1, 51)
        ]
        data = pd.DataFrame(rows, columns="user method rank item".split())
        _, _, stats = self.plot("item_overlap", data.sample(frac=1, random_state=1))
        self.assertEqual(stats["mean_iou"]["same"], [1] * 5)
        self.assertAlmostEqual(stats["mean_iou"]["partial"][0], 2 / 3)
        self.assertAlmostEqual(stats["mean_iou"]["partial"][-1], (1 + 45 / 55) / 2)
        data.loc[0, "item"] = 2
        with self.assertRaisesRegex(ValueError, "Repeated item"):
            self.plot("item_overlap", data)

    def test_stream_fading_updates_even_when_the_other_class_arrives(self) -> None:
        """Express the last recall directly as weights of the original events."""
        scores, start = fading_score(np.array([1, 0, 1, 0]), np.array([1, 0, 0, 0]))
        self.assertEqual(start, 1)
        self.assertEqual(scores[0], 1)
        expected = np.sqrt(0.995**2 / (1 + 0.995**2))
        np.testing.assert_allclose(scores[1:], [expected, expected])
        d = self.samples["decayed_gmean"][0].copy()
        with self.assertRaisesRegex(ValueError, "Time gaps"):
            self.plot("decayed_gmean", d[d.step != 100])
        d.loc[0, "truth"] = 1 - d.loc[0, "truth"]
        with self.assertRaisesRegex(ValueError, "truth varies"):
            self.plot("decayed_gmean", d)

    def test_inventory_explicit_zeros_and_distinct_thresholds(self) -> None:
        """An absent label is neither a log-bar at one nor a few-shot candidate."""
        data = pd.DataFrame({"label": list("abcdef"), "count": [0, 1, 5, 6, 10, 11]})
        fig, _, stats = self.plot("label_inventory", data)
        self.assertEqual(stats["absent"], 1)
        self.assertEqual(stats["count_1_to_10"], 4)
        self.assertEqual(stats["count_over_10"], 1)
        self.assertEqual(fig.axes[0].get_yscale(), "log")
        self.assertTrue((fig.axes[0].lines[0].get_ydata() > 0).all())
        with self.assertRaisesRegex(ValueError, "observed label"):
            self.plot("label_inventory", data.assign(count=0))

    def test_fewshot_uses_group_relative_ranks_and_eligible_documents(self) -> None:
        """Rank outside-group decoys first, and make the two valid supports unequal."""
        rows = []
        for method in ("A", "B"):
            for doc, truth in enumerate(({0, 1}, {0}, set())):
                for k in range(102):
                    n = 0 if k == 100 else (6 if k == 101 else (5 if k else 1))
                    rows.append(
                        (doc, method, f"{k:03d}", n, int(k in truth), 200 if k >= 100 else -k)
                    )
        d = pd.DataFrame(rows, columns="doc method label train_n truth score".split())
        _, _, stats = self.plot("fewshot_recall", d.sample(frac=1, random_state=193))
        self.assertEqual((stats["candidates"], stats["eligible"], stats["excluded"]), (100, 2, 1))
        self.assertEqual(stats["recall"]["A"][:2], [0.75, 1])
        d.loc[0, "truth"] = 0
        with self.assertRaisesRegex(ValueError, "truth varies"):
            self.plot("fewshot_recall", d)

    def test_class_fid_retains_losses_hidden_by_centered_smoothing(self) -> None:
        """A one-class regression must remain visible in the raw audit."""
        d = self.samples["fid_gain"][0].copy()
        d["ddpm_fid"] = 10
        d["cbdm_fid"] = 8
        d.loc[d.class_index.eq(40), "cbdm_fid"] = 11
        d.loc[d.class_index.eq(0), "cbdm_fid"] = 9
        _, _, stats = self.plot("fid_gain", d.sample(frac=1, random_state=55))
        self.assertEqual(stats["raw"][40], -1)
        self.assertAlmostEqual(stats["centered_mean"][0], 5 / 3)
        self.assertAlmostEqual(stats["centered_mean"][40], 7 / 5)
        self.assertEqual(stats["hidden_regressions"], [40])
        d.loc[99, "train_n"] = 5000
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            self.plot("fid_gain", d)

    def test_generators_share_balanced_reference_by_class(self) -> None:
        """Real and generated counts are evaluation design, not train counts."""
        d = self.samples["fid_by_class"][0].copy()
        _, _, stats = self.plot("fid_by_class", d.sample(frac=1, random_state=21))
        self.assertEqual(stats["class_order"][0], "airplane")
        first = d[(d.method == "DDPM") & (d.label == "airplane")].fid.iloc[0]
        self.assertAlmostEqual(stats["fid"]["DDPM"][0], first)
        d.loc[0, "real_n"] = 5
        with self.assertRaisesRegex(ValueError, "5000 real"):
            self.plot("fid_by_class", d)

    def test_fid_progress_requires_a_fixed_few_shot_reference(self) -> None:
        """A point at 2M exposed real images belongs to the second checkpoint."""
        data = self.samples["fid_progress"][0].copy()
        _, _, stats = self.plot("fid_progress", data.sample(frac=1, random_state=230))
        self.assertEqual(stats["reals"][:2], [0, 2000000])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.plot("fid_progress", data.iloc[1:])
        data.loc[0, "subset"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "fixed few-shot"):
            self.plot("fid_progress", data)

    def test_diffusion_ablations_do_not_confuse_ticks_with_evaluations(self) -> None:
        """Steps are 0.2 even though the rendered x-axis uses ticks 0.25 apart."""
        for kind, key in [("diffusion_weight", "tau_ratio"), ("guidance_curve", "omega")]:
            d = self.samples[kind][0].copy()
            fig, _, stats = self.plot(kind, d)
            if key == "omega":
                np.testing.assert_allclose(np.diff(stats[key]), 0.2)
                np.testing.assert_allclose(np.diff(fig.axes[0].get_xticks()), 0.25)
            else:
                self.assertEqual(stats[key], [0.1, 0.5, 1, 2, 5])
                with self.assertRaisesRegex(ValueError, "CBDM only"):
                    self.plot(kind, d.assign(method="DDPM"))
            with self.assertRaisesRegex(ValueError, "10000 generated"):
                self.plot(kind, d.assign(generated_n=50000))
            with self.assertRaisesRegex(ValueError, "grid"):
                self.plot(kind, d[d[key] != 1])


if __name__ == "__main__":
    unittest.main()
