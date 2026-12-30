import csv
import tempfile
import unittest
from pathlib import Path

from fppi.core import ROOT
from fppi.reporting.api import reproduce
from fppi.reporting.paper import compare


class PaperTests(unittest.TestCase):
    def test_logs_match_manuscript_tables_and_all_figure_points(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = reproduce(out)
            self.assertEqual(result["source_runs"], 54)
            self.assertEqual(result["supervised_epochs"], 2700)
            self.assertEqual(result["checked_rows"]["table4.csv"], 18)
            self.assertEqual(result["checked_rows"]["figure7_curve_values.csv"], 700)
            self.assertEqual(result["checked_rows"]["figure8_first_hits.csv"], 6)
            self.assertEqual(round(result["cached_online_savings_pct"]["effv2"], 1), 37.4)
            self.assertEqual(round(result["cached_online_savings_pct"]["mbv2"], 1), 26.8)
            with (out / "paper_seeds.csv").open(encoding="utf-8-sig", newline="") as f:
                self.assertTrue(all(r["ap_ep0"] == "" for r in csv.DictReader(f)))
            with (out / "tableS2.csv").open(encoding="utf-8-sig", newline="") as f:
                group = next(r for r in csv.DictReader(f) if r["hit_rate"] == "2/3")
            self.assertEqual(group["online_tta_min"], "--")
            self.assertEqual(group["total_tta_min"], "--")
            table = out / "table3.csv"
            source = table.read_text(encoding="utf-8-sig")
            self.assertIn("0.5148", source)
            table.write_text(source.replace("0.5148", "0.5149"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ep1_ap50"):
                compare(out, ROOT / "reproduction" / "reference" / "expected")

    def test_cannot_overwrite_reference(self):
        with self.assertRaisesRegex(ValueError, "overwrite"):
            reproduce(ROOT / "reproduction" / "reference" / "expected")
