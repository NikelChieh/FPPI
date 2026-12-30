"""Run one serial schedule. Each stage gets a fresh interpreter and a private GPU lock."""
import datetime
import json
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path
from . import atomic, read, sha, select, config, generation, identities
from . import hardware, preflight


def timestamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def completed(job,cfg):
    out = Path(cfg["work"])/job["id"]
    file = out/"done.json"
    if not file.is_file():
        return None
    d = read(file)
    if d.get("smoke") or d["job"]!=job or d["generation"]!=generation(cfg):
        raise ValueError(f"Different protocol or implementation: {out}. Use a separate work directory.")
    if job["stage"]=="eval" and not 0 < d["threshold"] == 0.75*d["ap"] <= 0.75:
        raise ValueError("Invalid teacher evaluation")
    if job["stage"] in ("S1","S2"):
        target = Path(d["model_path"]).resolve()
        if not target.is_relative_to(out.resolve()) or sha(target)!=d["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint invalid at {out}")
    if d.get("metrics_sha256") and sha(d["metrics_path"])!=d["metrics_sha256"]:
        raise ValueError(f"Metrics altered at {out}")
    return d


def _commit(job, cfg, out, result, identity):
    if result.get("smoke") or generation(cfg)!=identity["generation"]:
        raise ValueError("Simulation results or changed implementation cannot be committed")
    if job["stage"] in ("S1","S2"):
        model = Path(result["model_path"]).resolve()
        if not model.is_relative_to(out) or sha(model)!=result["checkpoint_sha256"]:
            raise ValueError("Checkpoint mismatch")
    if job["stage"]=="S2":
        first=0 if job["dataset"]=="COCO" else 1
        rows=result["history"]
        if [r["epoch"] for r in rows] != list(range(first,51)) or not all(0<=r["ap"]<=1 for r in rows):
            raise ValueError("Incomplete or invalid supervised metrics")
    if "metrics_path" in result:
        result["metrics_sha256"]=sha(result["metrics_path"])
    atomic(out/"done.json",dict(result, **identity, completed_at=timestamp()))


def worker(job, cfg, expected, calibration=False):
    work = Path(cfg["work"])
    checks = preflight.inspect(cfg,[job])
    if checks["errors"]:
        raise RuntimeError(checks["errors"])
    cfg["data_fingerprint"]=checks["data"][job["dataset"]]
    if generation(cfg)!=expected:
        raise RuntimeError("Environment, data or implementation changed since planning")
    with hardware.job_lock(work,job["id"]), hardware.reserve(cfg,work) as report:
        if not calibration:
            if completed(job,cfg):
                return
            for dep in select(job_id=job["id"], dependencies=True):
                if dep["id"]!=job["id"] and not completed(dep,cfg):
                    raise ValueError("Missing prerequisite: "+dep["id"])
        for v in ("YOLO_CONFIG_DIR","MPLCONFIGDIR"):
            Path(os.environ[v]).mkdir(parents=True,exist_ok=True)
        run_id=uuid.uuid4().hex
        out=work/(("calibration-"+run_id) if calibration else job["id"])
        if out.is_symlink() or out.resolve().parent!=work:
            raise ValueError("Invalid output directory")
        out.mkdir(exist_ok=True)
        identity=dict(job=job, **identities(cfg))
        run=out/"run.json"
        if run.exists() and read(run)["identity"]!=identity:
            raise ValueError("Partial stage has different inputs. Select another output root.")
        if not run.exists() and any(out.iterdir()):
            raise ValueError("Refusing to adopt a nonempty run folder without its identity")
        metadata=dict(identity=identity, config=cfg, startup=report, environment=checks,
                      hostname=platform.node(), pid=os.getpid(), run_id=run_id, started_at=timestamp())
        atomic(run,metadata)
        atomic(out/"attempts"/(run_id+".json"),metadata)
        os.chdir(out)
        import torch
        device=torch.device("cuda:0")
        metadata["runtime"]=preflight.runtime(device,cfg,job["dataset"]=="COCO")
        metadata["runtime"]["gpu"]=torch.cuda.get_device_name(0)
        atomic(run,metadata)
        if calibration:
            from fppi.coco.calibration import calibrate
            print(json.dumps(calibrate(cfg,out,device,job["arch"]),default=str),flush=True)
            return
        if job["dataset"]=="COCO":
            from fppi.coco.runner import run as engine
        else:
            from fppi.kitti.runner import run as engine
        torch.cuda.reset_peak_memory_stats(device)
        result=engine(job,cfg,work,device)
        result["peak_reserved_bytes"]=torch.cuda.max_memory_reserved(device)
        result["peak_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
        _commit(job,cfg,out,result,dict(identity,run_id=run_id))


def launch(cfg, jobs, gpu=None, *, calibration=False):
    checks=preflight.inspect(cfg,jobs)
    if checks["errors"]:
        raise RuntimeError(checks["errors"])
    cfg=hardware.choose(cfg,gpu)
    root=Path(cfg["work"])
    log=root/"launches"/uuid.uuid4().hex
    log.mkdir(parents=True)
    atomic(log/"plan.json",dict(config=cfg, jobs=jobs, checks=checks))
    print(f"Launch log: {log}",flush=True)
    for j in jobs:
        cfg["data_fingerprint"]=checks["data"][j["dataset"]]
        if not calibration and completed(j,cfg):
            print("Verified complete:",j["id"],flush=True)
            continue
        print(timestamp(), "Starting",j["id"],"GPU",cfg["gpu_index"],flush=True)
        command=[sys.executable,"-B","-m","fppi.core.execution",str(log/"plan.json"),j["id"],
                 generation(cfg),"calibration" if calibration else "formal"]
        state=dict(job=j,started=timestamp(),state="running",gpu=cfg["gpu_uuid"])
        atomic(log/"state.json",state)
        with (log/(j["id"]+".log")).open("x",encoding="utf-8") as stream:
            child=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,
                                 PYTHONUNBUFFERED="1", PYTHONUTF8="1"))
        state.update(exit_code=child.returncode,finished=timestamp(),state="failed" if child.returncode else "completed")
        atomic(log/"state.json",state)
        if child.returncode:
            raise RuntimeError(f"Failed: {j['id']}. Inspect {log}")
        print(timestamp(), "Completed",j["id"],flush=True)
    return dict(log=str(log),status="complete")


if __name__=="__main__":
    path,key,expected,kind=sys.argv[1:]
    plan=read(path)
    job=select(job_id=key)[0]
    if job not in plan["jobs"]:
        raise ValueError("Job is absent from the selected plan")
    worker(job,plan["config"],expected,kind=="calibration")
