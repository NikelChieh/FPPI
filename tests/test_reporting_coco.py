import csv
import tempfile
import unittest
from pathlib import Path

from fppi.core import ROOT
from fppi.reporting.api import reproduce
from fppi.reporting.coco_paper import compare


class COCOPaperTests(unittest.TestCase):
    def test_coco_logs_match_table5_and_figure9(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = reproduce(out, dataset="coco")
            coco = result["coco"]
            self.assertEqual(coco["source_records"], 15)
            self.assertAlmostEqual(coco["teacher_ap"], 0.3733458296398079, places=12)
            self.assertAlmostEqual(coco["threshold"], 0.2800093722298559, places=12)
            self.assertEqual(result["checked_rows"]["table5.csv"], 6)
            self.assertEqual(result["checked_rows"]["coco_summary.csv"], 8)
            self.assertEqual(result["checked_rows"]["coco_comparisons.csv"], 12)
            self.assertEqual(result["checked_rows"]["figure9_curve_values.csv"], 306)

            with (out / "table5.csv").open(encoding="utf-8-sig", newline="") as f:
                t5 = {(r["arch"], r["arm"]): r for r in csv.DictReader(f)}
            self.assertEqual(t5["effv2", "B"]["ep0_ap"], "0.3669")
            self.assertEqual(t5["effv2", "B"]["aulc"], "0.3733")
            self.assertEqual(t5["effv2", "B"]["delta_aulc"], "+0.1404")
            self.assertEqual(t5["effv2", "B"]["e2a"], "1*")
            self.assertEqual(t5["mbv2", "B"]["ep0_ap"], "0.3408")
            self.assertEqual(t5["mbv2", "B"]["delta_aulc"], "+0.1369")
            self.assertEqual(t5["effv2", "C_default"]["aulc"], "0.3114")

            tfile = out / "table5.csv"
            src = tfile.read_text(encoding="utf-8-sig")
            tfile.write_text(src.replace("0.3669", "0.3670"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ep0_ap"):
                compare(out, ROOT / "reproduction" / "coco" / "expected")

    def test_cannot_overwrite_coco_reference(self):
        with self.assertRaisesRegex(ValueError, "overwrite"):
            reproduce(ROOT / "reproduction" / "coco" / "expected", dataset="coco")

    def test_coco_figure9_export(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = reproduce(out, figures=True, dpi=120, dataset="coco")
            self.assertEqual(result["figures"], [9])
            for ext in ("png", "pdf", "svg"):
                self.assertTrue((out / f"Figure_9.{ext}").is_file())
