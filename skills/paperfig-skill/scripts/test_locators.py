"""Test citation alignment, local-only PDF selection and conservative failure modes."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import catalogue
import gallery
import verify_sources as audit
from paperfig.atlas import figure_pages, load_atlas, source_locations


class LocatorTests(unittest.TestCase):
    """Make an accidental page, source or figure mismatch visible."""

    @classmethod
    def setUpClass(cls) -> None:
        """Use actual source records but never require a PDF or Poppler for tests."""
        cls.atlas = load_atlas()

    def test_multi_page_links_match_all_readers(self) -> None:
        """The PubMed figure in the appendix is not on the Reuters page."""
        kind = "text_cooccurrence"
        style = self.atlas["styles"][kind]
        self.assertEqual(figure_pages(style), {2: 2, 3: 8})
        self.assertEqual(
            source_locations(style), [("mltext", "Fig. 2", 2), ("mltext", "Fig. 3", 8)]
        )
        for output in (
            gallery.describe_plot(self.atlas, kind),
            catalogue.markdown(self.atlas),
            gallery.card(kind, style, self.atlas["papers"], 1, "style.json"),
        ):
            for page in (2, 8):
                self.assertIn(f"2021.emnlp-main.643.pdf#page={page}", output)

    def test_inconsistent_page_maps_are_rejected(self) -> None:
        """Neither an extra page nor a dropped figure should be silently accepted."""
        style = self.atlas["styles"]["text_cooccurrence"]
        for mapping in ({"2": 2}, {"2": 8, "3": 8}, {"2": 2, "3": True}, {"2": 2, "3": 8, "4": 9}):
            with self.subTest(mapping=mapping), self.assertRaisesRegex(ValueError, "figure pages"):
                figure_pages(dict(style, figure_pages=mapping))
        for locator in ("Fig. 0", "Figs. 9-2", "Figs. 2, 3", "Fig. 2/3", "Figure ?"):
            with self.subTest(locator=locator), self.assertRaises(ValueError):
                figure_pages(dict(style, sources=[["mltext", locator]]))

    def test_caption_heuristic_and_matching_digits(self) -> None:
        """Do not mistake figure 10 or nested number 1.2 for figure 1."""
        for line in ("Figure 10: blah", "Fig. 1.2. Bar", "config. 1: foo", "no text"):
            self.assertEqual(audit.classify(line, 1), "not_found")
        for line in ("See Fig. 1(a)", "Fig. 1 An unpunctuated caption", "Figure 1 shows data"):
            self.assertEqual(audit.classify(line, 1), "mention_only")
        for line in ("Fig. 1. Caption", "Figure 1: Caption", "FIG.\n1: Caption"):
            self.assertEqual(audit.classify(line, 1), "caption_pattern")

    def test_extended_and_main_captions_are_not_interchangeable(self) -> None:
        """The same number can occur in the main text and Extended Data."""
        self.assertEqual(audit.classify("Fig. 1 | A", 1, extended=True), "not_found")
        self.assertEqual(audit.classify("Extended Data Fig. 1 | B", 1), "not_found")
        self.assertEqual(audit.classify("Fig. 1 | A", 1), "caption_pattern")
        self.assertEqual(
            audit.classify("Extended Data Fig. 1 | B", 1, extended=True), "caption_pattern"
        )

    def test_lettered_appendix(self) -> None:
        """Do not accept an unrelated unprefixed figure in place of a lettered one."""
        self.assertEqual(figure_pages(self.atlas["styles"]["region_temperature"]), {6: 29})
        self.assertEqual(audit.classify("Figure C.6: Panel", 6, prefix="C."), "caption_pattern")
        self.assertEqual(audit.classify("Figure C.6: Panel", 6), "not_found")
        self.assertEqual(audit.classify("Figure 6: Panel", 6, prefix="C."), "not_found")

    def test_one_extract_for_two_figures_on_the_same_page(self) -> None:
        """Search both boundaries and expose different results on one physical page."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "kcue.pdf").write_bytes(b"fixture")
            with patch.object(audit, "pdf_text", return_value="See Fig. 9 in Fig. 8: test") as read:
                report = audit.verify(self.atlas, folder, ["kcue"])
            figures = [r for r in report["locators"] if r["plot"] == "cost_tradeoff"]
            self.assertEqual([r["figure"] for r in figures], [8, 9])
            self.assertEqual([r["status"] for r in figures], ["caption_pattern", "mention_only"])
            self.assertEqual([c.args[1] for c in read.call_args_list].count(10), 1)
            self.assertNotIn(directory, json.dumps(report))
            self.assertNotIn("See Fig.", json.dumps(report))

    def test_explicit_map_multiple_pages_and_missing_or_private_source(self) -> None:
        """Keep filesystem paths private; do not infer success from a filename."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "personal copy.pdf"
            path.write_bytes(b"content")
            mapping = folder / "private.json"
            mapping.write_text(
                json.dumps({"mltext": path.name, "draft": path.name}), encoding="utf-8"
            )
            with patch.object(
                audit,
                "pdf_text",
                side_effect=["Fig. 2: test", subprocess.CalledProcessError(1, "pdf")],
            ) as read:
                result = audit.verify(self.atlas, mapping, ["mltext", "smote"])
                self.assertEqual([call.args[1] for call in read.call_args_list], [2, 8])
                self.assertEqual(read.call_args_list[0].args[0], path)
            self.assertEqual(
                result["counts"]["status"],
                {"caption_pattern": 1, "read_error": 1, "missing_pdf": 2},
            )
            self.assertNotIn("personal copy", json.dumps(result))
            self.assertEqual(len(result["papers"]["mltext"]["pdf_sha256"]), 64)
            atlas = {
                "papers": {
                    **self.atlas["papers"],
                    "draft": {"kind": "manuscript", "title": "Test draft", "url": None},
                },
                "styles": {
                    **self.atlas["styles"],
                    "local": {"mode": "manuscript", "sources": [["draft", "Fig. 4"]], "page": 1},
                },
            }
            with patch.object(audit, "pdf_text", return_value="Fig. 4: Private"):
                private = audit.verify(atlas, mapping, ["draft"])
                public = audit.verify(atlas, mapping)
            self.assertNotIn("draft", public["papers"])
            self.assertNotIn("pdf_sha256", private["papers"]["draft"])
            self.assertEqual(private["counts"]["plots"], 1)
            self.assertNotIn("personal copy", json.dumps(private))
            self.assertTrue(all(row["plot"] != "samples" for row in public["locators"]))
            with self.assertRaisesRegex(ValueError, "Unknown paper"):
                audit.verify(self.atlas, mapping, ["no_such_paper"])

    def test_audit_never_overwrites_a_report(self) -> None:
        """A second check needs a different output file."""
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "previous.json"
            report.write_text("previous", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                audit.write_report({}, report)
            self.assertEqual(report.read_text(encoding="utf-8"), "previous")


if __name__ == "__main__":
    unittest.main()
