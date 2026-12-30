"""CPU-only COCO regression tests on generated images. No server or downloads."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("pycocotools")

from fppi.core import ROOT, TEACHER, all_jobs, atomic, config, generation, read, sha
from fppi.coco.fixture import synthetic
from fppi.coco.models import (
    ORIGINAL_PATH,
    ORIGINAL_STARTS,
    ORIGINAL_TEACHER,
    fixed_stats,
    frozen_default,
    matching,
    parts,
    reset_path,
    student,
    teacher,
)
from fppi.coco.runner import _validate_request, paired_check, run
from fppi.kitti.controls import configure, state_hash


@pytest.fixture
def options(tmp_path):
    """A scratch COCO dataset with the actual 80 category names."""
    cfg = config()
    cfg.update(
        coco_root=str(tmp_path / "coco"),
        work=str(tmp_path / "run"),
        min_disk_gib=0.05,
        coco_references="",
        teacher=str(ROOT / "assets/teachers/yolov8n.pt"),
        teacher_sha256=ORIGINAL_TEACHER,
    )
    if not Path(cfg["teacher"]).is_file():
        pytest.skip("COCO teacher absent")
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        synthetic(Path(cfg["coco_root"]), teacher(cfg).names)
        yield cfg
    finally:
        torch.set_num_threads(old)


def _stage(arm, stage, epochs=1, arch="mbv2"):
    found = [
        j
        for j in all_jobs()
        if (j["dataset"], j["arch"], j["arm"], j["stage"], j["seed"]) == ("COCO", arch, arm, stage, 1)
    ]
    assert len(found) == 1
    return dict(found[0], epochs=epochs)


def _execute(job, cfg, work):
    result = run(job, cfg, work, "cpu", smoke=True)
    assert result["smoke"]
    atomic(work / job["id"] / "done.json", dict(**result, job=job, generation=generation(cfg)))
    return result


def test_invalid_route_and_corrupted_pair(tmp_path):
    job = _stage("C_default", "S2", 50)
    _validate_request(job, {"teacher_sha256": ORIGINAL_TEACHER}, False)
    for replacement in (
        {"depends": ""},
        {"epochs": 0},
        {"dataset": "KITTI"},
        {"arm": "A"},
        {"source": "imagenet"},
        {"id": "../untrusted"},
        {"seed": 0},
    ):
        with pytest.raises(ValueError):
            _validate_request({**job, **replacement}, {"teacher_sha256": ORIGINAL_TEACHER}, False)
    paired_check(tmp_path, "check.json", {"x": 1})
    paired_check(tmp_path, "check.json", {"x": 1})
    with pytest.raises(RuntimeError):
        paired_check(tmp_path, "check.json", {"x": 2})


def test_analytic_matching_and_gradient():
    # Identical DFL distributions and class logits displaced by 2 give MSE = 4.
    target = [torch.zeros((2, 144, n, n)) for n in (8, 4, 2)]
    output = [torch.cat((t[:, :64], t[:, 64:] + 2), dim=1).requires_grad_() for t in target]
    loss = matching(output, target)
    assert loss.item() == pytest.approx(4.0)
    loss.backward()
    assert all(torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0 for t in output)


@pytest.mark.parametrize("arch", ["mbv2", "effv2"])
def test_original_fingerprints_and_bn_only_intervention(options, arch):
    t = teacher(options)
    trained, _ = student(options, arch, t)
    matched, mapping = student(options, arch, t, random_path=True)
    b0, p0 = parts(trained)
    assert b0 == parts(matched)[0] and p0 != parts(matched)[1]
    assert fixed_stats(trained) == fixed_stats(matched)
    assert parts(matched) == ORIGINAL_STARTS[arch]
    assert p0 == ORIGINAL_PATH
    params = state_hash(dict(matched.named_parameters()))
    reset_path(matched, mapping)
    configure(matched, dict(scope="backbone", path_bn="fixed"), 8)
    frozen_default(matched)
    assert parts(matched)[0] == b0 and fixed_stats(matched) != fixed_stats(trained)
    assert params == state_hash(dict(matched.named_parameters()))
    assert sum(r.get("source") == "default_BN" for r in mapping) == 90
    assert [row["student"] for row in mapping if row["copied"]] == ["20.dfl.conv.weight"]


def test_controlled_stages_and_shared_joint_checkpoint(options, tmp_path):
    work = tmp_path / "out"
    assert _execute(TEACHER, options, work)["threshold"] >= 0
    s1, s2 = {}, {}
    for arm in ("A", "B", "C", "C_default", "DE", "D", "E"):
        if arm in ("B", "C", "C_default", "DE"):
            job = _stage(arm, "S1")
            record = _execute(job, options, work)
            folder = work / job["id"]
            s1[arm] = read(folder / "entry.json")
            assert s1[arm]["entry_backbone"] != record["backbone"]
            assert (s1[arm]["entry_path"] == record["path"]) == (arm != "DE")
            assert read(folder / "before_update.json")["optimizer_steps"] == 0
            assert len(record["history"]) == 1
            (folder / "resume.pt").unlink()
        if arm == "DE":
            continue
        job = _stage(arm, "S2")
        record = _execute(job, options, work)
        folder = work / job["id"]
        assert [r["epoch"] for r in record["history"]] == [0, 1]
        assert record["optimizer_steps"] > 0 and len(read(folder / "inputs.json")) == 3
        assert sha(record["model_path"]) == record["checkpoint_sha256"]
        s2[arm] = read(folder / "entry.json")
        (folder / "resume.pt").unlink()
    assert len({r["start_backbone"] for r in (*s1.values(), *s2.values())}) == 1
    assert len({s2[k]["entry_path"] for k in ("A", "B", "C", "C_default", "D")}) == 1
    assert s2["E"]["entry_path"] != s2["D"]["entry_path"]
    assert s2["D"]["entry_backbone"] == s2["E"]["entry_backbone"]
    assert s2["D"]["upstream"] == s2["E"]["upstream"]
    assert s1["C"]["initial_path"] == s1["C_default"]["original_random_path"]
    assert s1["C"]["entry_path"] != s1["C_default"]["entry_path"]
    job = _stage("C_default", "S2")
    wrong = _stage("C", "S1")
    with pytest.raises(RuntimeError, match="Upstream stage"):
        _execute(dict(job, id="bad_route", depends=wrong["id"]), options, work)


@pytest.mark.parametrize("arm,stage", [("B", "S1"), ("A", "S2")])
def test_epoch_recovery(options, tmp_path, arm, stage):
    job = _stage(arm, stage, epochs=2)
    resumed, uninterrupted = tmp_path / "resume", tmp_path / "fresh"
    with pytest.raises(InterruptedError):
        run(job, options, resumed, "cpu", smoke=True, interrupt_epoch=1)
    recovered = _execute(job, options, resumed)
    fresh = _execute(job, options, uninterrupted)
    for name in ("backbone", "path", "optimizer_steps"):
        assert recovered[name] == fresh[name]
    assert len(recovered["history"]) == len(fresh["history"])
    for a, b in zip(recovered["history"], fresh["history"]):
        assert {k: v for k, v in a.items() if k != "seconds"} == {
            k: v for k, v in b.items() if k != "seconds"
        }
    assert not recovered["timing_gaps"]
