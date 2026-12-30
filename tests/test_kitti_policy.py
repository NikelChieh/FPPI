"""No dataset, torch, or GPU required. Validate the whole KITTI job dependency graph."""
import unittest

from fppi.core import ROOT, all_jobs, read
from fppi.kitti.policy import portable_batches, validate_job, verify_parent


class TestKITTIPolicy(unittest.TestCase):
    def setUp(self):
        self.p = read(ROOT / "configs/protocols/kitti_v3.json")
        self.jobs = {j["id"]: j for j in all_jobs() if j["dataset"] == "KITTI"}

    def test_graph_and_joint_reuse(self):
        paper = []
        for job in self.jobs.values():
            policy = validate_job(job, self.p)
            if job["priority"] == "KITTI_PAPER" and job["stage"] == "S2":
                paper.append((job["arm"], job["seed"], job["arch"]))
            if not job["depends"]:
                continue
            parent = self.jobs[job["depends"]]
            record = dict(job=parent, optimizer_steps=11220, generation="v3", start_sha256="b")
            verify_parent(job, policy, record, "v3", "b")
            with self.assertRaises(RuntimeError):
                verify_parent(job, policy, record, "wrong", "b")
            with self.assertRaises(RuntimeError):
                verify_parent(job, policy, dict(record, job=dict(parent, seed=7)), "v3", "b")
            if job["arm"] == "joint7_common_keep":
                self.assertEqual(parent["arm"], "joint7_update")
                self.assertEqual(policy["entry"], "common_keep")
                self.assertEqual(validate_job(parent, self.p)["entry"], "native_keep")
        self.assertEqual(len(paper), 54)
        self.assertEqual(len(set(paper)), 54)
        self.assertEqual({a for a, _, _ in paper}, set(self.p["arms"]) - {"random7_matched_bn"})

    def test_not_allowed(self):
        c = next(j for j in self.jobs.values() if j["arm"] == "C_default" and j["stage"] == "S1")
        for changes in (dict(epochs=29), dict(id="../bad"), dict(arch="other"), dict(arm="direct"),
                        dict(arm="joint7_common_keep"), dict(arm="A"), dict(depends="../other")):
            with self.assertRaises(RuntimeError):
                validate_job(dict(c, **changes), self.p)

    def test_historical_inputs(self):
        evidence = read(ROOT / "configs/protocols/kitti_streams.json")
        self.assertEqual(set(evidence["states"]), {"effv2", "mbv2"})
        self.assertEqual(set(evidence["seeds"]), {"1", "2", "3"})
        for record in evidence["seeds"].values():
            self.assertEqual(len(record["S1"]), 90)
            self.assertEqual(len(record["S2"]), 3)
            for i, batch in enumerate(record["S2"]):
                self.assertEqual(len(batch["image_paths"]), 16)
                self.assertEqual(batch["image_sha256"], record["S1"][i])
                relocated = dict(batch, image_paths=["new/root/" + n for n in batch["image_paths"]])
                self.assertEqual(portable_batches([relocated]), [batch])


if __name__ == "__main__":
    unittest.main()
