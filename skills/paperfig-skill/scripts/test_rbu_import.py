"""Exercise the author-file adapter without distributing the source data."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import prepare_rbu as rbu


class AuthorImportTests(unittest.TestCase):
    """Check the input boundary, chart-specific availability and provenance."""

    def test_reject_unverified_file_before_parsing(self) -> None:
        """An unrelated results table must not be interpreted as author data."""
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "results.csv"
            source.write_bytes(b"Algorithm,Parameters\r\nRBU,{}\r\n")
            dest = Path(temp) / "out"
            with patch.object(rbu.ast, "literal_eval", side_effect=AssertionError("parsed")):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    rbu.convert(source, dest)
            self.assertFalse(dest.exists())
            raw = source.read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(rbu._read(source, hashlib.sha256(raw).hexdigest(), csv=True), raw)

    def test_published_profile_recognition_and_rounding(self) -> None:
        """Read spaced dataset names but reject omissions and duplicate rows."""
        text = "a vs b 2.4 200 10 21.00 30.00 17.99 31.00\nx 1.8 84 2 10 10 0 80"
        names = {"a_vs_b", "x"}
        table = rbu.profiles(text, names).set_index("dataset")
        self.assertAlmostEqual(table.loc["a_vs_b", "rare"], 17.99)
        self.assertEqual(table.loc["x", "safe"], 10)
        for invalid in (text.splitlines()[0], text + "\n" + text, text.replace("17.99", "0")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Table 1"):
                rbu.profiles(invalid, names)

    def test_omit_rank_files_without_source_and_check_hashes(self) -> None:
        """The two available logs must have verified hashes and no inferred ranks."""
        sweep = pd.DataFrame({"setting": [0.1, 0.01]})
        final = pd.DataFrame({"classifier": ["NB", "KNN"], "value": [0.7, 0.6]})
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(rbu, "trials", return_value=(sweep, final)),
        ):
            location = Path(temp)
            for name in ("one", "two"):
                dest = location / name
                report = rbu.convert(location / "raw.csv", dest)
                self.assertEqual(set(report["outputs"]), {"rbu_sweep", "nb_outcomes"})
                self.assertEqual(report["outputs"]["nb_outcomes"]["rows"], 1)
                self.assertFalse((dest / "type_ranks.csv").exists())
                self.assertNotIn(str(location), json.dumps(report))
                for key, expected in report["outputs"].items():
                    actual = hashlib.sha256((dest / (key + ".csv")).read_bytes()).hexdigest()
                    self.assertEqual(actual, expected["sha256"])
                with self.assertRaisesRegex(ValueError, "new directory"):
                    rbu.convert(location / "raw.csv", dest)
            for file in (location / "one").iterdir():
                self.assertEqual(file.read_bytes(), (location / "two" / file.name).read_bytes())

    def test_disagreement_does_not_publish_partial_outputs(self) -> None:
        """Check the table independently before committing any of the four outputs."""
        final = pd.DataFrame({"dataset": ["a"], "classifier": ["NB"], "value": [0.8]})
        profile = "a 2.1 12 2 40 30 20 10"
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(rbu, "trials", return_value=(final, final)),
            patch.object(rbu, "_read", return_value=b"verified"),
            patch.object(rbu, "_page", return_value=profile),
            patch.object(rbu, "table_three", return_value=pd.DataFrame({"match": [True, False]})),
        ):
            location = Path(temp)
            with self.assertRaisesRegex(ValueError, "Table 3 disagreement"):
                rbu.convert(location / "a", location / "out", location / "b")
            self.assertFalse((location / "out").exists())

    def test_incomplete_published_coefficients_fail_closed(self) -> None:
        """A partial OCR extraction is not evidence for completing the matrix."""
        with self.assertRaisesRegex(ValueError, "metric order"):
            rbu.table_three("AUC +0.0000 +0.1200 +0.2312 -0.1234", pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
