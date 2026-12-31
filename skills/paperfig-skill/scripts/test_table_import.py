"""Exercise PDF adapters without keeping source PDFs or result tables in the skill."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import prepare_tables as imports
import source_inputs


def _adult() -> str:
    """Build distinct, valid AUC/error blocks, using the paper's metadata only."""
    lines = ["2 5 10 20 23.9* 30 40 50 60 70 80 90 95"]
    for offset, start in enumerate((0.6, 10.0)):
        for i, budget in enumerate(imports.BUDGETS):
            name = "ADULT" if i == offset == 0 else "|"
            values = " ".join(f"{start + i / 100 + c / 1000:.3f}" for c in range(13))
            lines.append(f"{name} {budget} {values}")
    return "\n".join(lines)


def _subgroups() -> str:
    """Use a reversed header, and two additional datasets not in the main plot."""
    header = [*reversed(imports.PANELS), "MetaShift", "CheXpert"]
    rows = ["Algorithm " + " ".join(header) + " Avg"]
    for i, name in enumerate(imports.METHODS):
        cells = " ".join(f"{k + 20 + i}.0 ±0.1" for k in range(len(header)))
        rows.append(f"{name} {cells} 0.0")
    return "\n".join(rows)


def _heatmap() -> str:
    """Generate boxes in reverse reading order and include an adjacent color tick."""
    words = ['<word xMin="534" xMax="536" yMin="275.3">90.00</word>']
    for panel in range(4):
        for j in range(9):
            x = 83.5 + panel * 123.43 + (j % 3) * 26.98
            y = 275.3 + (j // 3) * 27.85
            words.append(
                f'<word xMin="{x - 1}" xMax="{x + 1}" yMin="{y}">{10 * panel + 10 + j}.00</word>'
            )
    return "<page>" + "".join(reversed(words)) + "</page>"


def _fedlc() -> str:
    """Mark row and column ordering with two nonidentical synthetic partitions."""
    lines = []
    for client in range(5):
        vals = [5000 if label // 2 == client else 0 for label in range(10)]
        lines.append(vals + [1000] * 10)
    lines.append(list(range(10)) * 2)
    return "\n".join(
        " ".join("".join("\0" + chr(int(x) + 19) for x in str(n)) for n in row) for row in lines
    )


class ImportTests(unittest.TestCase):
    """Guard against both parse failures and plausible but incorrect transcriptions."""

    def test_adult_alignment(self) -> None:
        """AUC and error are matched by budget, not by a stray adjacent row."""
        text = _adult()
        table = imports.adult_table(text)
        self.assertEqual(len(table), 117)
        self.assertAlmostEqual(table.iloc[4].minority_pct, 23.9)
        self.assertAlmostEqual(table.iloc[-1].auc, 0.692)
        self.assertAlmostEqual(table.iloc[-1].error_pct, 10.092)
        for bad in (
            text.replace("23.9*", "23.9"),
            text.replace("1/128", "1/64", 1),
            text.rsplit("\n", 1)[0],
            text.replace("ADULT", "PHONE"),
        ):
            with self.assertRaises(ValueError):
                imports.adult_table(bad)

    def test_subgroup_header_and_error_semantics(self) -> None:
        """Do not assume table order or use the average as an extra dataset."""
        text = _subgroups()
        frame = imports.subgroup_table(text)
        self.assertEqual(frame.shape, (90, 7))
        self.assertEqual(frame.iloc[0].dataset, "Waterbirds")
        self.assertEqual(float(frame.iloc[0].score_pct), 29.0)
        self.assertEqual(set(frame.error_type), {"reported"})
        self.assertEqual(set(frame[frame.measure == "accuracy"].dataset), {"Living17"})
        self.assertEqual(
            set(frame[frame.measure == "min_attr_auroc"].dataset), {"CXRMultisite", "MIMICNotes"}
        )
        for bad in (
            text.replace("CheXpert", "CelebA"),
            text.replace("±0.1", "", 1),
            text + "\n" + text.splitlines()[1],
            text.replace("JTT", "JTT2"),
        ):
            with self.assertRaises(ValueError):
                imports.subgroup_table(bad)

    def test_box_coordinates_ignore_colorbar_labels(self) -> None:
        """Keep four panels and distinguish rows from columns."""
        page = _heatmap()
        frame = imports.subgroup_heatmap(page)
        self.assertEqual(len(frame), 36)
        result = imports.stage_summary(frame)
        self.assertEqual(result["CI"]["mean_wga_pct"][2], [36, 37, 38])
        self.assertNotIn("dataset", frame)
        self.assertEqual(result["AG"]["scope"], "published_mean")
        first = page[6 : page.index("</word>") + 7]
        for bad in (page.replace(first, ""), page.replace(first, first + first), "<malformed>"):
            with self.assertRaises(ValueError):
                imports.subgroup_heatmap(bad)

    def test_fedlc_zero_cells_and_digit_map(self) -> None:
        """Zero cells are observations, and the header calibrates the glyph encoding."""
        text = _fedlc()
        frame = imports.client_table(text)
        self.assertEqual(frame["count"].tolist()[:4], [5000, 5000, 0, 0])
        self.assertEqual(frame["count"].tolist()[-10:], [1000] * 10)
        for bad in (text[:-1], text.replace("\0\x18", "\0\x17", 1), text.split("\n", 1)[1]):
            with self.assertRaises(ValueError):
                imports.client_table(bad)

    def test_unverified_document_is_never_parsed(self) -> None:
        """Only the pinned bytes may reach an external parser."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(imports, "pdf_page") as parse:
            pdf = Path(tmp) / "wrong.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            out = Path(tmp) / "out"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                imports.convert("fedlc", pdf, out)
            parse.assert_not_called()
            self.assertFalse(out.exists())

    def test_valid_shape_but_wrong_values_do_not_publish(self) -> None:
        """Class totals alone are not evidence of an exact transcription."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(imports, "verified_bytes", return_value=b"verified"),
            patch.object(imports, "pdf_page", return_value=_fedlc()),
        ):
            out = Path(tmp) / "checked"
            with self.assertRaisesRegex(ValueError, "transcription"):
                imports.convert("fedlc", Path(tmp) / "source.pdf", out)
            self.assertFalse(out.exists())

    def test_provenance_and_no_overwrites(self) -> None:
        """Write plain canonical UTF-8 bytes and record exactly the bytes on disk."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            data = pd.DataFrame({"value": [0, 10]})
            report = source_inputs.publish(out, {"points": data}, {"paper": "test"})
            payload = (out / "points.csv").read_bytes()
            self.assertEqual(payload, b"value\n0\n10\n")
            self.assertEqual(
                report["outputs"]["points"]["sha256"], hashlib.sha256(payload).hexdigest()
            )
            self.assertEqual(
                json.loads((out / "provenance.json").read_text(encoding="utf-8")), report
            )
            with self.assertRaisesRegex(ValueError, "new directory"):
                source_inputs.publish(out, {"points": pd.DataFrame()}, {})

    def test_missing_poppler_stops_extraction(self) -> None:
        """A missing dependency is not a blank but valid paper."""
        with patch.object(source_inputs.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "Poppler"):
                source_inputs.pdf_page(b"checked", 6, "-layout")


if __name__ == "__main__":
    unittest.main()
