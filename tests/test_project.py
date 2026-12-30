import json
from pathlib import Path
from unittest.mock import patch
import pytest
from fppi.core import ROOT, config, atomic, generation, all_jobs, jobs, select, read, sha
from fppi.core import preflight, hardware
from fppi.core.datasets import split_ids, unpack_coco
from fppi.core.execution import completed, _commit
from fppi.core.plan import PAPER
from fppi.cli import main


def test_complete_graph():
    assert len(jobs())==75
    assert len(all_jobs())==len({j["id"] for j in all_jobs()})==186
    stages=select("KITTI_PAPER")
    expected={(a,s,c) for a in ("effv2","mbv2") for s in (1,2,3) for c in PAPER}
    assert {(j["arch"],j["seed"],j["arm"]) for j in stages if j["stage"]=="S2"}==expected
    for j in all_jobs():
        ordered = select(job_id=j["id"],dependencies=True)
        assert ordered[-1]==j
        if j["depends"]:
            assert j["depends"] in {v["id"] for v in ordered[:-1]}
    assert [j["stage"] for j in select("KITTI_DEFAULT","mbv2",3,dependencies=True)]==["probe","S1","S2"]
    assert [j["arm"] for j in select("P2","effv2",1,"D",dependencies=True)]==["T","DE","D"]
    assert [j["arm"] for j in select("KITTI_PAPER","mbv2",1,"joint7_common_keep",dependencies=True)]==[
        "joint7_update","joint7_common_keep"]
    assert "random7_matched_bn" not in PAPER


def test_host_independent_identity(tmp_path):
    first=config()
    other=dict(first,work=str(tmp_path),gpu_index=10,gpu_uuid="GPU-x",coco_root="moved",repo="moved")
    assert generation(first)==generation(other)
    assert generation(first)!=generation(dict(other,data_fingerprint="other-split"))
    assert generation(first)!=generation(dict(other,teacher_sha256="unapproved"))


def test_machine_and_dry_run(tmp_path,monkeypatch,capsys):
    machine=tmp_path/"machine.yaml"
    machine.write_text("work: "+(tmp_path/"results").as_posix()+"\n")
    monkeypatch.delenv("FPPI_RUNS_DIR",raising=False)
    assert main(["--machine",str(machine),"run","--suite","COCO_DEFAULT","--arch","mbv2","--seed","1","--dry-run"])==0
    assert json.loads(capsys.readouterr().out)["total"]==3
    assert not (tmp_path/"results").exists()
    assert main(["run"])==2
    machine.write_text("work: assets\n")
    with pytest.raises(ValueError):
        config(machine)


def test_cohort_assets_and_release():
    assert not preflight.verify_lock()
    p0_report = preflight.inspect_assets(select("P0"))
    if (ROOT / "assets/teachers/yolov8n.pt").is_file():
        assert not p0_report["errors"]
    else:
        assert "Missing assets/teachers/yolov8n.pt" in p0_report["errors"]
    assert "assets/starts/effv2/starts/trained7.pt" in preflight.assets_for(select("KITTI_DEFAULT"))
    assert not any("kitti" in s for s in preflight.assets_for(select("COCO_DEFAULT")))
    assert sha(ROOT/"configs/jobs/p0_p4.csv")==read(ROOT/"configs/protocols/origin.json")["p0_p4_sha256"]


def test_corrupted_or_simulated_commit(tmp_path):
    cfg=dict(config(),work=str(tmp_path))
    j=select("P0","effv2",1,"A")[0]
    out=tmp_path/j["id"]
    out.mkdir()
    identity=dict(job=j,generation=generation(cfg))
    with pytest.raises(ValueError):
        _commit(j,cfg,out,{"smoke":True},identity)
    atomic(out/"done.json",dict(identity,model_path=str(out/"weights.pt"),checkpoint_sha256="fake"))
    (out/"weights.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        completed(j,cfg)


def test_auto_skips_busy_gpu_and_inherited_mask(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES",raising=False)
    cards=[dict(index=2,uuid="A",free_mib=24000),dict(index=3,uuid="B",free_mib=23999)]
    def snapshot(c,p):
        return dict(blockers=["occupied"] if c["gpu_index"]==2 else [])
    with patch.object(hardware,"_gpus",return_value=cards), patch.object(hardware,"status",side_effect=snapshot):
        assert hardware.choose(config(),"auto")["gpu_index"]==3
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES","2")
        with pytest.raises(RuntimeError):
            hardware.choose(config(),"auto")


def test_explicit_splits_and_restricted_unzip(tmp_path):
    import zipfile
    p=tmp_path/"split.txt"
    p.write_text("000012\n000012\n")
    with pytest.raises(ValueError):
        split_ids(p)
    for split in ("train2017","val2017","annotations_trainval2017"):
        with zipfile.ZipFile(tmp_path/(split+".zip"),"w") as z:
            z.writestr("../escaped","never")
            if split=="train2017":
                z.writestr("train2017/000000000123.jpg",b"sample")
    dest=tmp_path/"coco"
    unpack_coco(tmp_path,dest)
    assert (dest/"train2017/000000000123.jpg").read_bytes()==b"sample"
    assert not (tmp_path/"escaped").exists()
    (dest/"train2017/000000000123.jpg").write_bytes(b"change")
    with pytest.raises(ValueError):
        unpack_coco(tmp_path,dest)


def test_bundled_kitti_splits_match_protocol():
    splits = ROOT / "configs/datasets/splits"
    tr = split_ids(splits / "train.txt")
    va = split_ids(splits / "val.txt")
    assert len(tr) == 5984 and len(va) == 1497
    assert not (set(tr) & set(va))
    assert set(tr) | set(va) == {f"{i:06d}" for i in range(7481)}
    streams = read(ROOT / "configs/protocols/kitti_streams.json")["seeds"]
    stream_ids = {Path(p).stem for s in streams.values() for b in s["S2"] for p in b["image_paths"]}
    assert stream_ids <= set(tr)
