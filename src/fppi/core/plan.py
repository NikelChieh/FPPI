"""A single immutable job graph. No framework imports, implicit training or model downloads."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PRIORITIES = ("P0", "P1", "P2", "P3", "P4")
TEACHER = dict(id="COCO_teacher", priority="teacher", arch="yolov8n", source="teacher",
               seed=0, arm="T", stage="eval", depends="", epochs=0, dataset="COCO")
PAPER = ("warm7_keep", "frozen7_keep", "joint7_update", "joint7_common_keep",
         "C_default", "gt_kd7", "gt_gt7", "direct", "cross")
SUITES = ("teacher", *PRIORITIES, "COCO_DEFAULT", "KITTI_PAPER", "KITTI_DEFAULT",
          "KITTI_MATCHED", "KITTI_PROBE", "ALL")


def jobs():
    with (ROOT / "configs/jobs/p0_p4.csv").open(encoding="utf-8-sig", newline="") as f:
        return [dict(r, epochs=int(r["epochs"]), seed=int(r["seed"])) for r in csv.DictReader(f)]


def _additional():
    for arch, label in (("effv2", "EfficientNetV2"), ("mbv2", "MobileNetV2")):
        for seed in (1, 2, 3):
            def build(arm, stage, upstream="", suite="KITTI_PAPER"):
                coco = suite == "COCO_DEFAULT"
                prefix = label if coco else "KITTI_" + arch
                return dict(id=f"{prefix}_s{seed}_{arm}_{stage}", dataset="COCO" if coco else "KITTI",
                            priority=suite, arch=arch, source="random", seed=seed, arm=arm, stage=stage,
                            epochs={"S1": 30, "S2": 50, "probe": 0}[stage], depends=upstream)
            if seed == 1:
                yield build("C_default", "probe", suite="KITTI_PROBE")
            c = build("C_default", "S1", suite="COCO_DEFAULT")
            yield c
            yield build("C_default", "S2", c["id"], "COCO_DEFAULT")
            for arm in (*PAPER, "random7_matched_bn"):
                suite = "KITTI_MATCHED" if arm == "random7_matched_bn" else "KITTI_PAPER"
                base = ""
                if arm == "joint7_common_keep":
                    base = build("joint7_update", "S1")["id"]
                elif arm not in ("warm7_keep", "direct", "cross"):
                    start = build(arm, "S1", suite=suite)
                    yield start
                    base = start["id"]
                yield build(arm, "S2", base, suite)


def all_jobs():
    plan = [TEACHER.copy(), *jobs(), *_additional()]
    seen = {}
    for j in plan:
        if j["id"] in seen or not j["id"].replace("_", "").isalnum():
            raise ValueError("Duplicate or unsafe job ID")
        if dep := j["depends"]:
            other = seen[dep]
            if other["stage"] != "S1" or any(j[k] != other[k] for k in ("seed", "arch", "dataset", "source")):
                raise ValueError(f"Unpaired input: {dep}")
        seen[j["id"]] = j
    return plan


def select(suite=None, arch=None, seed=None, arm=None, job_id=None, dependencies=False):
    if job_id and any([suite, arch, seed, arm]):
        raise ValueError("--job cannot be combined with filters")
    if not suite and not job_id:
        raise ValueError("Select --suite or --job")
    plan = all_jobs()
    def match(j):
        if job_id:
            return j["id"] == job_id
        if suite == "KITTI_DEFAULT":
            if (j["priority"], j["arm"]) != ("KITTI_PAPER", "C_default"):
                return False
        elif suite != "ALL" and j["priority"] != suite:
            return False
        return (not arch or j["arch"] == arch) and (not seed or j["seed"] == seed) and (not arm or j["arm"] == arm)
    selected = [j for j in plan if match(j)]
    if not selected:
        raise ValueError("No matching jobs")
    if not dependencies:
        return selected
    ids = {j["id"] for j in selected}
    ids.update(j["depends"] for j in selected if j["depends"])
    ids.update(f"KITTI_{j['arch']}_s1_C_default_probe" for j in selected
               if j["dataset"] == "KITTI" and j["arm"] == "C_default")
    if any(j["dataset"] == "COCO" for j in selected):
        ids.add(TEACHER["id"])
    return [j for j in plan if j["id"] in ids]
