"""Toy trajectories to check formulas, censoring, and separation of cohorts."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fppi.core import TEACHER, jobs, all_jobs
from fppi.reporting.api import summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.out = self.work / "tables"

    def add(self, job, **changes):
        row = dict(job=job, generation="test-run", seconds=500)
        if job["stage"] == "S1":
            row["seconds"] = 25
        elif job["stage"] == "eval":
            row.update(ap=0.5, threshold=0.375)
        else:
            start = 0 if job["dataset"] == "COCO" else 1
            row["history"] = [dict(epoch=e, ap=0.2 + 0.01 * e, seconds=e * 10) for e in range(start, 51)]
        row.update(changes)
        path = self.work / job["id"] / "done.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(row), encoding="utf8")
        return row

    def rows(self, name):
        with (self.out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_plan_all_seeds_and_d_e_setup_counted_once(self):
        self.add(TEACHER)
        for job in jobs():
            row = self.add(job)
            if job["stage"] == "S2" and job["arm"] == "B":
                for r in row["history"]:
                    r["ap"] += job["seed"] * 0.01
                self.add(job, history=row["history"])
        result = summarize(self.work, self.out)
        self.assertEqual(result["completed_s2"], 48)
        self.assertEqual(result["complete_groups"], 16)
        self.assertEqual(result["paired_contrasts"], 11)
        self.assertEqual(result["completed_s1_seconds"], 27 * 25)
        groups = self.rows("groups")
        self.assertEqual(len(groups), 16)
        self.assertAlmostEqual(float(groups[0]["aulc_1_10_mean"]), .255)
        self.assertEqual(groups[0]["mean_curve_e2a"], "18")
        for g in groups:
            if g["dataset"] == "KITTI":
                self.assertEqual(g["ap_ep0_mean"], "")
                self.assertAlmostEqual(float(g["tau"]), .50)
            if g["arm"] in ("D", "E"):
                self.assertAlmostEqual(float(g["total_tta_s_mean"]), 205)
        contrasts = [row for row in self.rows("paired") if row["metric"] == "aulc_1_10"]
        self.assertEqual(len(contrasts), 11)
        for row in contrasts:
            if row["dataset"] == "KITTI":
                self.assertEqual(row["contrast"], "B-A")
            if row["contrast"] == "B-A":
                self.assertAlmostEqual(float(row["delta_mean"]), .02)
                self.assertAlmostEqual(float(row["delta_sd"]), .01)

    def test_mean_curve_not_mean_hit_and_unreached_not_zero(self):
        self.add(TEACHER)
        for job in jobs():
            if job["priority"] == "P0" and job["arm"] == "A":
                # Epoch 0 separately meets the threshold in all three seeds.
                # Epoch 1 individual AP: 0.7, 0.7, 0.1. Third seed never hits.
                rows = [dict(epoch=e, ap=.7 if e == 0 or job["seed"] < 3 else .1,
                             seconds=e*10) for e in range(51)]
                self.add(job, history=rows)
        summarize(self.work, self.out)
        g = self.rows("groups")[0]
        self.assertEqual(g["mean_curve_e2a"], "1")
        self.assertEqual(g["hits"], "2")
        self.assertEqual(g["met_ep0_count"], "3")
        self.assertEqual(g["online_tta_s_mean"], "")
        self.assertEqual(g["total_tta_s_mean"], "")
        self.assertEqual(self.rows("seeds")[-1]["censor_epoch"], "50")

    def test_partial_and_inconsistent_metadata(self):
        self.add(TEACHER)
        j = jobs()[0]
        row = self.add(j)
        result = summarize(self.work, self.out)
        self.assertEqual(result["complete_groups"], 0)
        self.assertEqual(self.rows("coverage")[0]["missing_seeds"], "2 3")
        self.assertEqual(self.rows("paired"), [])
        self.add(j, generation="rerun")
        with self.assertRaisesRegex(ValueError, "generation"):
            summarize(self.work, self.out)
        row["history"][1]["epoch"] = 0
        self.add(j, history=row["history"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(self.work, self.out)
        self.add(j)
        self.add(jobs()[3], **{"generation": "test-run"})
        p = self.work / jobs()[3]["id"] / "done.json"
        p.write_text(json.dumps(row), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "identity"):
            summarize(self.work, self.out)

    def test_missing_dependency_or_threshold(self):
        self.add(jobs()[0])
        with self.assertRaisesRegex(ValueError, "teacher"):
            summarize(self.work, self.out)
        self.add(TEACHER, smoke=True)
        with self.assertRaisesRegex(ValueError, "Smoke"):
            summarize(self.work, self.out)
        self.add(TEACHER)
        self.add(jobs()[2])
        with self.assertRaisesRegex(ValueError, "dependency"):
            summarize(self.work, self.out)


    def test_default_and_matched_controls_do_not_pool(self):
        for job in all_jobs():
            self.add(job, generation=job["dataset"] + "-cohort")
        result = summarize(self.work, self.out)
        self.assertEqual(result["generations"], {"COCO": "COCO-cohort", "KITTI": "KITTI-cohort"})
        self.assertEqual(result["completed_s2"], 48 + 54 + 6 + 6)
        self.assertEqual(result["complete_groups"], 38)
        groups = self.rows("groups")
        for dataset, matched in (("COCO", "C"), ("KITTI", "random7_matched_bn")):
            names = [row["arm"] for row in groups if row["dataset"] == dataset and row["arch"] == "effv2"]
            self.assertEqual(names.count(matched), 1)
            self.assertEqual(names.count("C_default"), 1)
        pairs = {r["contrast"] for r in self.rows("paired")}
        self.assertTrue({"cross-direct", "C_default-C", "B-C_default", "frozen7_keep-C_default"} <= pairs)

    def test_reject_wrong_parent(self):
        self.add(TEACHER)
        self.add(jobs()[1], checkpoint_sha256="first")
        self.add(jobs()[2], entry={"upstream": "other"})
        with self.assertRaisesRegex(ValueError, "dependency"):
            summarize(self.work, self.out)

    def test_rebuild_kitti_tables_from_new_runs_without_reaching_threshold(self):
        for job in all_jobs():
            if job["priority"] == "KITTI_PAPER":
                if job["stage"] == "S2":
                    history = [dict(epoch=e, ap=.1, ap50=.29, seconds=e * 5) for e in range(1, 51)]
                    self.add(job, history=history)
                else:
                    self.add(job)
        result = summarize(self.work, self.out)
        self.assertTrue(result["kitti_paper"])
        t = self.rows("kitti_paper/table4")
        self.assertEqual(len(t), 18)
        self.assertTrue(all(r["e2a"] == "--" and r["ep50_ap"] == "0.1000" for r in t))
        self.assertTrue(all(r["mean_hit_min"] == "" for r in self.rows("kitti_paper/figure8_first_hits")))

    def test_timing_gap_does_not_invalidate_accuracy(self):
        self.add(TEACHER)
        for job in jobs():
            if job["priority"] == "P0" and job["arm"] == "B":
                self.add(job, timing_gaps=job["seed"] == 1 and job["stage"] == "S1")
        summarize(self.work, self.out)
        group = self.rows("groups")[0]
        self.assertEqual(group["total_tta_s_mean"], "")
        self.assertTrue(group["online_tta_s_mean"])
        self.assertTrue(group["ap_ep50_mean"])


if __name__ == "__main__":
    unittest.main()
