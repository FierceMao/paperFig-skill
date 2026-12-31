"""Regression tests for event scoring, paired benchmarks and reporting boundaries."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import rankdata
from sklearn.metrics import f1_score

from paperfig.data import load_csv
from paperfig.event_affiliation import timeline_summary, zone_scores
from paperfig.event_ranges import intervals, range_rewards, range_scores
from paperfig.point_adjustment import adjust, correlation_summary, pa_summary, uniform_summary
from paperfig.rank_entropy import METRICS, entropy_summary
from paperfig.series_benchmark import pair_summary, ratio_summary
from paperfig.series_examples import time_series_examples
from paperfig.series_ranks import benchmark_summary
from paperfig.sources import SOURCE_PLOTS
from paperfig.style import resolve
import prepare_events
import prepare_tsb
from prepare_tables import adjustment_table


def _table(truth: list[int], pred: list[int]) -> pd.DataFrame:
    """Build a single test track with integer timestamps."""
    return pd.DataFrame(
        {
            "dataset": "A",
            "method": "M",
            "step": range(len(truth)),
            "truth": truth,
            "prediction": pred,
        }
    )


def _plot(kind: str, data: pd.DataFrame, **options: str) -> dict:
    """Collect audited values without saving or retaining the figure."""
    fig, _, values = SOURCE_PLOTS[kind](data, kind, "", resolve(kind, **options))
    plt.close(fig)
    return values


class TimeSeriesTests(unittest.TestCase):
    """Check independent calculations and malformed inputs for the time-series family."""

    @classmethod
    def setUpClass(cls) -> None:
        """Share deterministic, independently generated simulated inputs."""
        plt.switch_backend("Agg")
        cls.data = {name: pair[0] for name, pair in time_series_examples(173).items()}

    def tearDown(self) -> None:
        """Release figures allocated by rejected designs too."""
        plt.close("all")

    def test_intervals_include_both_boundaries(self) -> None:
        self.assertEqual(intervals(np.array([1, 1, 0, 1])).tolist(), [[0, 2], [3, 4]])
        self.assertEqual(intervals(np.zeros(3)).shape, (0, 2))
        for bad in ([[1, 0]], [1, 2], [1, np.nan]):
            with self.assertRaises(ValueError):
                intervals(np.array(bad))

    def test_fragmentation_and_position(self) -> None:
        """Two fragments penalize a single event, even with perfect precision."""
        frame = _table([1, 1, 1, 1, 1, 0], [1, 1, 0, 1, 0, 0])
        d = range_scores(frame)["datasets"]["A"]
        self.assertEqual(d["true_overlap_counts"], [2])
        self.assertEqual(d["Precision"]["Flat"], 1)
        for key in ("Recall", "Precision", "F1"):
            self.assertEqual(d[key]["Point"], d[key]["Singleton"])
        self.assertAlmostEqual(d["Recall"]["Point"], 3 / 5)
        self.assertAlmostEqual(d["Recall"]["Flat"], 3 / 10)
        self.assertAlmostEqual(d["Recall"]["Front"], 11 / 30)
        self.assertAlmostEqual(d["Recall"]["Back"], 7 / 30)
        self.assertAlmostEqual(d["Recall"]["Middle"], 5 / 18)
        self.assertAlmostEqual(d["F1"]["Flat"], 6 / 13)
        self.assertAlmostEqual(d["F1"]["Point"], f1_score(frame.truth, frame.prediction))

    def test_event_weighting_and_no_bridge(self) -> None:
        """One entirely missed singleton contributes the same as a longer hit run."""
        frame = _table([1, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0])
        d = range_scores(frame)["datasets"]["A"]
        self.assertEqual(d["Recall"]["Flat"], 0.5)
        self.assertEqual(d["Recall"]["Point"], 0.75)
        self.assertEqual(d["Precision"]["Flat"], 0.75)
        merged = range_rewards(frame.prediction.to_numpy(), frame.truth.to_numpy())
        self.assertEqual(merged["overlap_counts"], [1])
        for invalid in (
            frame.drop(1),
            frame.assign(prediction=0),
            frame.assign(truth=0),
            frame.assign(series=["X"] * 3 + ["Y"] * 3),
        ):
            with self.assertRaises(ValueError):
                range_scores(invalid)

    def test_strict_coverage_and_false_alarms(self) -> None:
        truth = np.array([0, 1, 1, 1, 1, 0, 1, 1])
        pred = np.array([1, 1, 0, 1, 0, 0, 0, 0])
        self.assertEqual(adjust(truth, pred, 49).tolist(), [1, 1, 1, 1, 1, 0, 0, 0])
        for k in (50, 100):
            np.testing.assert_array_equal(adjust(truth, pred, k), pred)
        for bad in (-1, 101, 0.5, True):
            with self.assertRaises(ValueError):
                adjust(truth, pred, bad)
        with self.assertRaises(ValueError):
            adjust(truth, pred[:-1], 0)

    def test_sweep_against_pointwise_expansion(self) -> None:
        d = self.data["pa_sweep"]
        report = pa_summary(d.sample(frac=1, random_state=32))
        for name, block in d.groupby("method"):
            y = block.truth.to_numpy()
            pred = (block.score > block.threshold).to_numpy()
            values = report["methods"][name]
            expected = [f1_score(y, adjust(y, pred, k)) for k in range(0, 101, 10)]
            np.testing.assert_allclose([row["f1"] for row in values["curve"]], expected)
            integral = sum(a + b for a, b in zip(expected, expected[1:])) / 20
            self.assertAlmostEqual(values["normalized_auc"], integral)
            self.assertAlmostEqual(expected[-1], f1_score(y, pred))
        zero = pa_summary(d.assign(score=d.threshold))
        self.assertTrue(all(x["hits_before"] == 0 for x in zero["methods"].values()))

    def test_unpaired_tracks_and_mixed_thresholds_are_rejected(self) -> None:
        d = self.data["pa_trace"]
        differ = d.copy()
        differ.loc[d.index[0], "score"] = 2
        with self.assertRaisesRegex(ValueError, "adjusted predictions differ"):
            _plot("pa_trace", differ)
        for invalid in (
            d.iloc[1:],
            d.assign(threshold=d.score),
            d.assign(split="train"),
            d.assign(series=d.method),
            d.assign(truth=d.index % 2),
        ):
            with self.assertRaises(ValueError):
                pa_summary(invalid)

    def test_method_correlation_requires_complete_pairs(self) -> None:
        d = self.data["pa_correlation"]
        self.assertEqual(len(correlation_summary(d)), 2)
        for broken in (d.iloc[1:], d.assign(f1_pa=0.3), d.assign(f1=87)):
            with self.assertRaises(ValueError):
                correlation_summary(broken)

    def test_uniform_single_segment_at_both_extremes(self) -> None:
        frame = pd.DataFrame(
            [("appendix", 0.25, n, x) for n in [1, 2] for x in [0.0, 0.5, 1.0]],
            columns="design prevalence length threshold".split(),
        )
        curves = uniform_summary(frame)["curves"]
        self.assertEqual(curves["2"]["recall"], [1, 0.75, 0])
        self.assertAlmostEqual(curves["1"]["appendix"][0], 0.4)
        self.assertAlmostEqual(curves["1"]["appendix"][1], 1 / 3)
        self.assertEqual(curves["2"]["appendix"][-1], 0)
        self.assertLess(curves["1"]["figure"][0], curves["1"]["appendix"][0])
        with self.assertRaises(ValueError):
            uniform_summary(frame.assign(design="figure"))

    def test_timeline_uses_supplied_tracks_and_full_window(self) -> None:
        d = self.data["event_timeline"]
        _, result = timeline_summary(d)
        self.assertEqual(result["tracks"]["trivial"], [[104, 125]])
        self.assertEqual(len(result["tracks"]["prediction"]), 13)
        for invalid in (
            d.assign(trivial=0),
            d.assign(zoom_start=125),
            d.assign(zoom_stop=221),
            d.assign(zoom_stop=96),
            d.drop(180),
        ):
            with self.assertRaises(ValueError):
                timeline_summary(invalid)

    def test_affiliation_recall_against_direct_quadrature(self) -> None:
        """Use the continuous survival function instead of the closed-form coefficients."""
        ps = [0.01, 0.2, 1 / 3, 0.5, 0.75, 0.999]
        result = zone_scores(pd.DataFrame({"proportion": ps}))
        for i, p in enumerate(ps):
            a = (1 - p) / 2
            for letter, pos in zip("abcd", [0, a / 2, a, 0.5]):

                def integrand(t: float) -> float:
                    distance = abs(t - pos)
                    return 1 - distance - min(distance, t, 1 - t)

                area = quad(integrand, a, 1 - a, points=[pos / 2, pos, 0.5, (1 + pos) / 2])[0]
                self.assertAlmostEqual(area / p, result["recall"][letter][i], places=10)
        self.assertLess(result["recall"]["c"][-1], 0.26)
        self.assertGreater(result["source_conflict"]["printed_c"][-1], 0.78)

    def test_exact_offset_for_taxi(self) -> None:
        rule = np.array([1, 1, 0])
        self.assertEqual(prepare_events.unique_offset(np.array([0, 1, 1, 0]), rule), 1)
        for invalid in ([1], [0, 0, 0], [1, 1, 0, 1, 1, 0]):
            with self.assertRaises(ValueError):
                prepare_events.unique_offset(np.array(invalid), rule)

    def test_mean_score_is_not_mean_rank(self) -> None:
        rows = [
            (dataset, str(i), method, s)
            for dataset in ("U", "M")
            for i, scores in enumerate([[0.99, 0.2, 0.1], [0.4, 0.5, 0.35], [0.4, 0.5, 0.35]])
            for method, s in zip("ABC", scores)
        ]
        data = pd.DataFrame(rows, columns="dataset series method vus_pr".split())
        for report in benchmark_summary(data, "series_ranks")["panels"].values():
            self.assertEqual(next(iter(report["scores"])), "A")
            self.assertEqual(next(iter(report["ranks"])), "B")
            self.assertEqual(report["distributions"]["A"], [0.99, 0.4, 0.4])
            self.assertAlmostEqual(report["ranks"]["B"], 4 / 3)
            self.assertGreater(report["cd"], 0)
            self.assertTrue(report["posthoc_exploratory"])
        for invalid in (data.iloc[:-1], data.assign(vus_pr=0.5)):
            with self.assertRaises(ValueError):
                benchmark_summary(invalid, "series_ranks")

    def test_tied_ranks_and_top_twelve_display(self) -> None:
        data = pd.DataFrame(
            [
                (d, i, str(m), float(m // 2) / 10)
                for d in ("U", "M")
                for i in range(4)
                for m in range(14)
            ],
            columns="dataset series method vus_pr".split(),
        )
        results = _plot("series_leaders", data)
        for info in results["panels"].values():
            self.assertEqual(len(info["scores"]), 14)
            self.assertEqual(info["ranks"]["12"], 1.5)
            self.assertEqual(info["ranks"]["13"], 1.5)
            self.assertEqual(info["ties"], 4)

    def test_point_and_sequence_overlap_but_event_counts_partition(self) -> None:
        d = self.data["series_groups"]
        stats = benchmark_summary(d, "series_groups")
        p = stats["panels"]
        self.assertGreater(stats["both_types"], 0)
        self.assertEqual(
            p["Point"]["n"] + p["Sequence"]["n"] - stats["both_types"], d.series.nunique()
        )
        self.assertEqual(p["Single"]["n"] + p["Multiple"]["n"], d.series.nunique())
        with self.assertRaises(ValueError):
            benchmark_summary(d.assign(point_event=1, sequence_event=1), "series_groups")

    def test_ratio_uses_raw_fraction_even_on_log_axes(self) -> None:
        d = pd.DataFrame(
            [
                (str(i), name, 1000, n, factor * n / 1000)
                for i, n in enumerate((1, 5, 50, 500))
                for name, factor in (("A", 1), ("B", 0.8))
            ],
            columns="series method steps anomaly_steps vus_pr".split(),
        )
        report = ratio_summary(d.sample(frac=1, random_state=67))
        for info in report["methods"].values():
            self.assertAlmostEqual(info["pearson"], 1)
            self.assertLess(info["pearson_log_diagnostic"], 0.93)
        for bad in (
            d.iloc[1:],
            d.assign(anomaly_steps=0),
            d.assign(vus_pr=0.5),
            d.assign(anomaly_steps=1),
            d.assign(steps=1),
        ):
            with self.assertRaises(ValueError):
                ratio_summary(bad)

    def test_wilcoxon_direction_and_zero_difference(self) -> None:
        d = pd.DataFrame(
            {
                "series": list("abcdef"),
                "baseline": "ZS",
                "candidate": "FT",
                "baseline_vus": 0.5,
                "candidate_vus": [0.25, 0.375, 0.5, 0.625, 0.875, 1.0],
            }
        )
        result = pair_summary(d)
        self.assertEqual([result[s] for s in ("wins", "ties", "losses")], [3, 1, 2])
        diff = d.candidate_vus.to_numpy() - 0.5
        diff = diff[diff != 0]
        expected = rankdata(abs(diff))[diff > 0].sum()
        self.assertAlmostEqual(result["wilcoxon"]["greater"]["statistic"], expected)
        for bad in (d.assign(candidate_vus=0.5), d.assign(baseline="FT"), d.assign(series="a")):
            with self.assertRaises(ValueError):
                pair_summary(bad)

    def test_runtime_is_arithmetic_and_device_is_fixed(self) -> None:
        d = self.data["series_runtime"]
        result = _plot("series_runtime", d)
        self.assertAlmostEqual(
            result["Set U"]["seconds"]["M01"],
            d[(d.dataset == "Set U") & (d.method == "M01")].seconds.mean(),
        )
        for bad in (d.iloc[1:], d.assign(device=d.series), d.assign(seconds=0)):
            with self.assertRaises(ValueError):
                _plot("series_runtime", bad)

    def test_entropy_weights_datasets_equally(self) -> None:
        """One stable dataset and one equally split, despite unequal sample sizes."""
        rows = [
            (dataset, str(i), name, metric, run, value, int(dataset == "V"))
            for dataset, count in (("U", 2), ("V", 6))
            for i in range(count)
            for name, value in (("A", 0.9 if dataset == "U" or i % 2 else 0.1), ("B", 0.5))
            for metric in METRICS
            for run in (1, 2)
        ]
        d = pd.DataFrame(rows, columns="dataset series method metric run value focus".split())
        info = entropy_summary(d)
        self.assertEqual(info["runs"], 2)
        self.assertEqual(info["focus"], "V")
        self.assertAlmostEqual(info["overall"]["rank"]["A"][0], 1.25)
        self.assertAlmostEqual(info["overall"]["entropy"]["A"][0], np.log(2) / 2)
        self.assertNotIn("Precision@k", info["families"]["Threshold-based"])
        for invalid in (
            d.iloc[1:],
            d.assign(run=d.run + 1),
            d.assign(focus=0),
            d[d.metric != "VUS_PR"],
        ):
            with self.assertRaises(ValueError):
                entropy_summary(invalid)

    def test_file_integrity_and_isolated_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for module, name in (
                (prepare_tsb, "uni_mergedTable_VUS-PR.csv"),
                (prepare_events, "machinetemp_groundtruth.gz"),
            ):
                (folder / name).write_bytes(b"not the released file")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    module.convert(folder, folder / "out")
                self.assertFalse((folder / "out").exists())
            csv = folder / "scores.csv"
            self.data["rank_entropy"].to_csv(csv, index=False)
            self.assertEqual(load_csv(csv, "rank_entropy", False).metric.nunique(), 13)
            with self.assertRaises(ValueError):
                load_csv(csv, "pa_trace", False)

    def test_table_extraction_preserves_column_roles(self) -> None:
        methods = [
            "USAD",
            "DAGMM",
            "LSTM-VAE",
            "OmniAnomaly",
            "THOC",
            "MSCRED",
            "GDN",
            "Case 1",
            "Case 2",
            "Case 3",
        ]
        raw = "SWaT WADI MSL SMAP SMD\n" + "\n".join(
            f"{name} 0.80 0.41 0.50 0.12" for name in methods
        )
        frame = adjustment_table(raw)
        self.assertEqual(len(frame), 16)
        self.assertFalse({"THOC", "MSCRED"}.intersection(frame.method))
        self.assertTrue(frame[frame.dataset == "WADI"].f1.eq(0.12).all())
        self.assertTrue(frame[frame.dataset == "SWaT"].f1_pa.eq(0.8).all())
        with self.assertRaises(ValueError):
            adjustment_table(raw.replace("GDN", "other"))

    def test_grid_can_be_disabled(self) -> None:
        """Supplying a line style must not force a disabled grid on."""
        name = "rank_entropy"
        look = resolve(name, {"grid": False})
        with plt.rc_context(look.rc()):
            fig, _, _ = SOURCE_PLOTS[name](self.data[name], name, "", look)
            for ax in fig.axes:
                self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines()))
                self.assertFalse(any(line.get_visible() for line in ax.get_ygridlines()))

    def test_restyling_preserves_every_time_series_statistic(self) -> None:
        self.assertEqual(len(self.data), 16)
        for kind, data in self.data.items():
            with self.subTest(kind=kind):
                self.assertEqual(_plot(kind, data), _plot(kind, data, theme="talk", palette="mono"))


if __name__ == "__main__":
    unittest.main()
