"""Job invariants shared by preflight tests and the CUDA runner. No torch import."""

from pathlib import Path

INJECTION = {("effv2", "imagenet"), ("mbv2", "imagenet"), ("mbv2", "coco")}
SEPARATE_SOURCE_ARMS = {"A": "warm7_keep", "B": "frozen7_keep"}


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def validate_job(job, protocol):
    for key in ("id", "depends"):
        value = job[key]
        check(isinstance(value, str) and (key == "depends" or value)
              and "/" not in value and chr(92) not in value and ":" not in value
              and value not in (".", "..") and (not value or Path(value).name == value),
              f"Invalid KITTI {key}")
    name, arch, stage = job["arm"], job["arch"], job["stage"]
    check(job["dataset"] == "KITTI" and arch in protocol["architectures"], "Unexpected KITTI architecture")
    check(type(job["seed"]) is int and job["seed"] in protocol["seeds"], "Unpaired KITTI seed")
    if job["source"] != "random":
        check((arch, job["source"]) in INJECTION and name in SEPARATE_SOURCE_ARMS,
              "Invalid injection arm or backbone")
        check(job["priority"] == ("P3" if arch == "effv2" else "P4"), "Unexpected KITTI priority")
        name = SEPARATE_SOURCE_ARMS[name]
    check(name in protocol["arms"], f"Unknown KITTI arm {name}")
    policy = protocol["arms"][name]
    phases = {"S1": protocol["phase1"]["epochs"], "S2": protocol["phase2"]["epochs"], "probe": 0}
    check(stage in phases and job["epochs"] == phases[stage], "Stage or epoch budget changed")
    if stage == "probe":
        check(name == "C_default" and job["seed"] == 1, "Unexpected probe")
    if stage == "S1":
        check(policy.get("phase1_epochs", 30) and "phase1_ref" not in policy,
              "Skipped or shared S1 cannot be trained separately")
    expect = stage == "S2" and policy.get("phase1_epochs", 30) > 0
    check(bool(job["depends"]) == expect, "Missing or unexpected S1 dependency")
    return policy


def verify_parent(job, policy, record, current_generation, start_sha256):
    parent = record["job"]
    expected = policy.get("phase1_ref", job["arm"])
    check(job["stage"] == "S2" and parent["stage"] == "S1"
          and parent["id"] == job["depends"] and parent["arm"] == expected
          and all(parent[key] == job[key] for key in ("dataset", "arch", "source", "seed"))
          and parent["epochs"] == 30 and record["optimizer_steps"] == 11220,
          "Mismatched KITTI S1 dependency")
    check(record["generation"] == current_generation and record["start_sha256"] == start_sha256,
          "Parent protocol or initial state changed")


def portable_batches(batches):
    return [dict(row, image_paths=[Path(p).name for p in row["image_paths"]]) for row in batches]
