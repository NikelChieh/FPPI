"""KITTI paper controls, C_default and P3–P4 injection.

The V3 loader has persistent worker RNGs. Re-enter an interrupted stage with a
fresh attempt, never silently resume an epoch with a different data stream.
An already committed S1 is immutable and can be reused by its authorized S2s.
"""
from __future__ import annotations

import copy
import csv
from contextlib import contextmanager, ExitStack
import hashlib
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
from uuid import uuid4

import torch

from fppi.core import ROOT, atomic, generation, read, sha, space
from . import controls as v3
from .distillation import KDContext, online_loss
from .policy import check, portable_batches, validate_job, verify_parent
from .starts import TEACHER, backbone, check_default, load_start, path_hash, require_file

PROTOCOL = ROOT / "configs/protocols/kitti_v3.json"
STREAMS = ROOT / "configs/protocols/kitti_streams.json"


def require_pin(cfg, device):
    uid = cfg["gpu_uuid"]
    check(uid.startswith("GPU-") and "," not in uid and os.getenv("CUDA_VISIBLE_DEVICES") == uid,
          "Expected exactly one GPU UUID in CUDA_VISIBLE_DEVICES")
    check(str(device) == "cuda:0" and torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0,
          "The worker requires exactly one visible CUDA device, local index 0")
    check(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("LOCAL_RANK", "-1")) == -1
          and int(os.getenv("RANK", "-1")) == -1, "DDP is not supported")


@contextmanager
def local_stack(cfg, device):
    """Local process only. No rewriting installed modules, data caches or GPU environment."""
    from ultralytics.engine import trainer, validator
    from ultralytics.utils import callbacks, checks, torch_utils
    from ultralytics.data import dataset, utils as data_utils

    def select(requested=None, *args, **kwargs):
        require_pin(cfg, device)
        check(str(requested) in ("0", str(device), cfg["gpu_uuid"]), f"Unexpected device: {requested}")
        return device

    def invalid_cache(*args, **kwargs):
        raise RuntimeError("KITTI label cache absent or stale. Rebuild separately before training.")

    check_data = data_utils.check_det_dataset

    def offline_data(path, *args, **kwargs):
        return check_data(path, autodownload=False)

    with ExitStack() as stack:
        for mod in (trainer, validator, torch_utils):
            stack.enter_context(patch.object(mod, "select_device", select))
        for mod in (trainer, validator):
            stack.enter_context(patch.object(mod, "check_det_dataset", offline_data))
        stack.enter_context(patch.object(dataset.YOLODataset, "cache_labels", invalid_cache))
        stack.enter_context(patch.object(checks, "check_pip_update_available", lambda: None))
        stack.enter_context(patch.object(callbacks, "add_integration_callbacks", lambda *_: None))
        stack.enter_context(patch.object(data_utils, "check_font", lambda *_: None))
        yield


def read_history(path, expected=50):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    history = []
    for i, row in enumerate(rows, 1):
        ap, t = float(row["metrics/mAP50-95(B)"]), float(row["time"])
        check(int(row["epoch"]) == i and 0 <= ap <= 1 and math.isfinite(t) and t >= 0
              and (not history or t >= history[-1]["seconds"]), "Invalid KITTI validation trajectory")
        history.append({"epoch": i, "ap": ap, "ap50": float(row["metrics/mAP50(B)"]), "seconds": t})
    check(len(history) == expected, f"Expected {expected} supervised epochs, got {len(history)}")
    return history


def path_input_probe(net, objective, loss):
    # Re-evaluate only the frozen path with independent leaves at the 3 interfaces.
    values=[capture.value.detach().requires_grad_(True) for capture in objective.student_features]
    past=dict(zip([3,4,7],values))
    x=values[-1]
    for m in net.model[8:]:
        if m.f!=-1:
            x=past[m.f] if isinstance(m.f,int) else [x if i==-1 else past[i] for i in m.f]
        x=m(x)
        past[m.i]=x
    target=objective.teacher_out.value
    cls,box=v3.output_loss(x,target,16,"confidence")
    torch.testing.assert_close(cls+box,loss.detach(),rtol=2e-5,atol=1e-6)
    grads=torch.autograd.grad(cls+box,values)
    terms=[float(sum(v3.output_loss([p]*3,[q]*3,16,"confidence")).detach()) for p,q in zip(x,target)]
    check(len(terms)==3 and sum(terms)>0,"missing scale")
    return dict(scale_losses=terms,p5_pct=100*terms[2]/sum(terms),
                interface_l2=float(torch.stack([g.double().norm() for g in grads]).norm()))


def _probe(net, teacher, objective, loss, parameters, sig, started, audit, teacher_hash, folder):
    diagnostic = path_input_probe(net, objective, loss)
    grads = torch.autograd.grad(loss, parameters)
    norm = torch.stack([g.double().norm() for g in grads]).norm()
    check(bool(torch.isfinite(norm)) and float(norm) > 0 and diagnostic["interface_l2"] > 0,
          "Invalid gradient at backbone or path input")
    check(path_hash(net) == audit["path_sha256"]
          and teacher_hash == v3.state_hash(teacher.state_dict()), "Frozen probe state changed")
    diagnostic.update(optimizer_steps=0, loss=float(loss.detach()), backbone_preclip_l2=float(norm),
                      first_batch=sig, handoff_verified=True, seconds=time.perf_counter() - started)
    path = folder / "probe.json"
    atomic(path, diagnostic)
    return dict(diagnostic, metrics_path=str(path))


def phase1(model, teacher, job, cfg, folder, device, protocol, data, audit, streams):
    probe = job["stage"] == "probe"
    policy = audit["policy"]
    conf = protocol["phase1"]
    arch = protocol["architectures"][job["arch"]]
    model.to(device)
    teacher.to(device).eval().requires_grad_(False)
    check(teacher.model[-1].nc == 7 and teacher.names == model.names, "KITTI teacher class mismatch")
    teacher_hash = v3.state_hash(teacher.state_dict())
    v3.configure(model, policy, 8)
    params = [p for p in model.parameters() if p.requires_grad]
    if not probe:
        opt = torch.optim.AdamW(params, lr=conf["lr"], weight_decay=conf["weight_decay"])
    v3.seed_all(job["seed"])
    loader = v3.build_phase1_loader(data, conf, job["seed"], protocol)
    check(loader.num_workers == conf["workers"], "Unexpected phase-1 worker count")
    total = conf["epochs"] * len(loader)
    if streams is not None:
        check(len(loader.dataset) == 5984 and len(loader) == 374 and total == 11220, "KITTI train split")
    if not probe:
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=conf["lr"], total_steps=total,
                                                       pct_start=conf["pct_start"], anneal_strategy="cos")
    objective = v3.Objective(model, teacher, policy, arch, protocol)
    metrics = folder / "loss.csv"
    hashes, epochs, step = [], [], 0
    frozen = policy["scope"] == "backbone"
    bn_keys = v3.bn_state_keys(model, 8)
    bn_before = v3.state_hash(model.state_dict(), bn_keys.__contains__)
    torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        with metrics.open("x", newline="", encoding="utf-8") as stream:
            out = csv.writer(stream)
            out.writerow(["epoch", "step", "total", "cls", "box", "gt", "preclip_l2", "lr"])
            for ep in range(1 if probe else conf["epochs"]):
                require_pin(cfg, device)
                space(folder, cfg)
                v3.configure(model, policy, 8)
                if job["arm"] == "C_default":
                    check_default(model)
                running, clipped = 0., 0
                for bi, batch in enumerate(loader):
                    if bi < 3:
                        sig = hashlib.sha256(batch["img"].contiguous().numpy().tobytes()).hexdigest()
                        if streams is not None:
                            check(streams["S1"][3 * ep + bi] == sig, f"Unpaired S1 batch {ep+1}/{bi}")
                        hashes.append(dict(epoch=ep+1, batch=bi, sha256=sig))
                    # Same as the original lpath_reconstruct.preprocess_img.
                    images = batch["img"].to(device, non_blocking=True).float() / 255.0
                    loss, items = objective.forward(images, conf, batch)
                    check(torch.isfinite(loss).item(), f"Non-finite KITTI loss at epoch {ep+1} batch {bi}")
                    if probe:
                        return _probe(model, teacher, objective, loss, params, sig, started,
                                      audit, teacher_hash, folder)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = float(torch.nn.utils.clip_grad_norm_(
                        params, conf["clip_grad_norm"], error_if_nonfinite=True))
                    if step == 0:
                        check(norm > 0 and any(p.grad is not None for p in model.model[:8].parameters()),
                              "No gradient reaches backbone")
                        check(not frozen or all(p.grad is None for p in model.model[8:].parameters()),
                              "Gradient reached frozen path")
                    opt.step()
                    schedule.step()
                    step += 1
                    running += float(loss.detach())
                    clipped += int(norm > conf["clip_grad_norm"])
                    if bi % 50 == 0 or bi + 1 == len(loader):
                        out.writerow([ep+1, step, float(loss.detach()), items.get("cls"), items.get("box"),
                                      items.get("gt"), norm, schedule.get_last_lr()[0]])
                        stream.flush()
                        atomic(folder / "progress.json", dict(epoch=ep+1, steps=step, loss=float(loss.detach()),
                                                               preclip_l2=norm, checked_batches=len(hashes)))
                check(step == (ep + 1) * len(loader), "Incomplete KITTI epoch")
                if frozen:
                    check(path_hash(model) == audit["path_sha256"], "Frozen path changed")
                if policy["path_bn"] == "fixed":
                    check(v3.state_hash(model.state_dict(), bn_keys.__contains__) == bn_before,
                          "Path BN buffers changed")
                epochs.append(dict(epoch=ep+1, mean_loss=running/len(loader), clipped=clipped, steps=step))
                atomic(folder / "epochs.json", epochs)
                atomic(folder / "input_hashes.json", hashes)
                print(f"{job['id']} epoch {ep+1}/{conf['epochs']} step {step}/{total}", flush=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
    finally:
        objective.close()
    check(step == total and len(hashes) == 3 * conf["epochs"], "Incomplete phase 1")
    check(v3.state_hash(teacher.state_dict()) == teacher_hash, "Frozen KITTI teacher changed")
    check(backbone(model) != audit["backbone_sha256"], "No backbone update")
    space(folder, cfg)
    weights = folder / "aligned.pt"
    # Match YOLO.save() storage round trip before constructing the S2 entry.
    state = model.cpu().eval().half().float().state_dict()
    check((not frozen or path_hash(model) == audit["path_sha256"]) and
          all(torch.isfinite(v).all().item() for v in state.values()), "Invalid pre-aligned state")
    torch.save(state, weights)
    return dict(seconds=seconds, optimizer_steps=step, model_path=str(weights), metrics_path=str(metrics),
                backbone_after=backbone(model), path_after=path_hash(model), matched_input_batches=len(hashes))


def restore(model, job, work, audit):
    upstream = (work / job["depends"]).resolve()
    check(upstream.parent == work and not (work / job["depends"]).is_symlink(), "Unsafe KITTI dependency")
    parent = read(upstream / "done.json")
    verify_parent(job, audit["policy"], parent, audit["generation"], audit["start_sha256"])
    weights = Path(parent["model_path"]).resolve()
    check(weights.is_relative_to(upstream), "Phase-1 checkpoint outside its job")
    require_file(weights, parent["checkpoint_sha256"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    check(backbone(model) == parent["backbone_after"] and path_hash(model) == parent["path_after"],
          "S1 checkpoint state changed")
    audit.update(phase1_seconds=parent["seconds"], phase1_sha256=parent["checkpoint_sha256"])


def make_entry(trained, aligned, policy):
    from ultralytics.nn.tasks import DetectionModel

    entry, details = v3.make_entry(DetectionModel, trained, aligned, policy["entry"], 8)
    check(backbone(entry) == backbone(aligned), "S2 backbone differs from S1 output")
    expected_path = path_hash(trained if policy["entry"] == "common_keep" else aligned)
    check(path_hash(entry) == details["path_sha256"] == expected_path, "Incorrect S2 path")
    return entry, details


def phase2(entry, job, cfg, folder, device, protocol, data, audit, streams):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import unwrap_model

    policy = audit["policy"]
    online = policy.get("online_kd")
    expected = v3.state_hash(entry.state_dict())
    if online:
        v3.seed_all(job["seed"])
        entry_file = Path(cfg["kitti_work"]) / job["arch"] / "starts" / "trained7.pt"
    else:
        entry_file = folder / "entry.pt"
        yaml = Path(cfg["repo"]) / protocol["architectures"][job["arch"]]["yaml"]
        v3.save_model(YOLO, yaml, entry, entry_file)
    wrapper = YOLO(str(entry_file))
    check(v3.state_hash(wrapper.model.float().state_dict()) == expected, "Entry changed after serialization")
    conf = protocol["phase2"]
    audit.update(entry_sha256=expected, entry_file_sha256=sha(entry_file))
    contexts = []

    def on_setup(trainer):
        require_pin(cfg, device)
        model = unwrap_model(trainer.model)
        check(model.model[-1].nc == 7 and v3.state_hash(model.state_dict()) == expected,
              "Supervised trainer changed the KITTI entry")
        check(trainer.device == device and not trainer.ddp and trainer.args.workers == conf["workers"]
              and trainer.train_loader.num_workers == conf["workers"] and not bool(trainer.amp),
              "Supervised device, workers or AMP mismatch")
        check(trainer.data["names"] == entry.names, "Teacher and KITTI classes differ")
        if streams is not None:
            check(len(trainer.train_loader.dataset) == 5984 and len(trainer.train_loader) == 374,
                  "KITTI train split changed")
        audit["optimizer"] = {"class": type(trainer.optimizer).__name__,
                              "groups": [{"lr": g["lr"], "weight_decay": g["weight_decay"]}
                                         for g in trainer.optimizer.param_groups]}
        if online:
            teacher = YOLO(str(cfg["kitti_teacher"])).model.float().to(device)
            check(teacher.model[-1].nc == 7 and teacher.names == entry.names, "Teacher classes changed")
            context = KDContext(model, teacher, online, policy["lambda_cls"], policy["lambda_box"])
            contexts.append(context)
            cleanup.enter_context(online_loss(context))
            v3.seed_all(job["seed"])
        atomic(folder / "entry_audit.json", audit)

    def guard(trainer):
        require_pin(cfg, device)
        space(folder, cfg)

    def check_stream(trainer):
        if trainer.epoch == 0:
            observed = portable_batches(trainer.seeded_input_audit)
            check(len(observed) == 3, "S2 first three input batches missing")
            if streams is not None:
                check(observed == streams["S2"], "Unpaired S2 samples or augmentations")
            audit.update(first_train_batches=observed)
            atomic(folder / "paired.json", observed)

    wrapper.add_callback("on_pretrain_routine_end", on_setup)
    wrapper.add_callback("on_train_epoch_start", guard)
    wrapper.add_callback("on_train_epoch_end", check_stream)
    if not online:
        v3.seed_all(job["seed"])
    with ExitStack() as cleanup:
        started = time.perf_counter()
        wrapper.train(trainer=v3.make_seeded_trainer(protocol), **conf, data=str(data), device="0",
                      seed=job["seed"], project=str(folder), name="supervised", exist_ok=False)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
    require_pin(cfg, device)
    check("first_train_batches" in audit and "optimizer" in audit, "Missing V3 audits")
    if online:
        check(len(contexts) == 1 and contexts[0].batches > 0, "No continual KD batches")
        audit["kd"] = contexts[0].report()
    out = folder / "supervised"
    metrics = out / "results.csv"
    return {"seconds": seconds, "model_path": str(out / "weights" / "last.pt"),
            "metrics_path": str(metrics), "history": read_history(metrics, conf["epochs"])}


def data_check(data):
    from ultralytics.data.utils import check_det_dataset

    check(data.is_file(), f"Missing KITTI YAML {data}")
    info = check_det_dataset(str(data), autodownload=False)
    for split, n in (("train", 5984), ("val", 1497)):
        folder = Path(info[split])
        check(folder.name == split and folder.parent.name == "images", f"Unexpected KITTI {split} layout")
        check(sum(1 for _ in folder.glob("*.png")) == n, f"KITTI {split} image count must be {n}")
        cache = folder.parent.parent / "labels" / (split + ".cache")
        check(cache.is_file(), f"Build KITTI cache before training: {cache}")
    return info


def _check_probe(job, work, audit):
    probe_id = f"KITTI_{job['arch']}_s1_C_default_probe"
    path = work / probe_id / "done.json"
    check(path.is_file(), f"Required zero-update probe not committed: {probe_id}")
    probe = read(path)
    check(probe["job"]["id"] == probe_id and probe["generation"] == audit["generation"] and
          probe["start_sha256"] == audit["start_sha256"] and probe["optimizer_steps"] == 0 and
          probe["handoff_verified"] and probe["interface_l2"] > 0, "Invalid C_default probe")


def run(job: dict, cfg: dict, work: Path, device: torch.device) -> dict:
    """Execute one checked attempt. Only the caller may issue the final done.json."""
    from ultralytics import YOLO
    import ultralytics

    protocol = read(PROTOCOL)
    policy = validate_job(job, protocol)
    require_pin(cfg, device)
    for phase in ("phase1", "phase2"):
        check(cfg["workers_kitti"] == protocol[phase]["workers"] == 8, "V3 requires eight train workers")
    check(Path(ultralytics.__file__).resolve().is_relative_to(
        Path(cfg["repo"]).resolve() / "ultralytics"), "Wrong Ultralytics fork")
    work = Path(work).resolve()
    out = work / job["id"]
    out.mkdir(exist_ok=True, parents=True)
    check(out.resolve().parent == work and not out.is_symlink() and not (out / "done.json").exists(),
          "Unsafe output or job already completed")
    space(out, cfg)
    result_file = out / "kitti_result.json"
    gen = generation(cfg)
    if result_file.exists():
        previous = read(result_file)
        check(previous["job"] == job and previous["generation"] == gen, "Former attempt differs")
        for key, digest in (("model_path", "checkpoint_sha256"), ("metrics_path", "metrics_sha256")):
            if key in previous:
                check(Path(previous[key]).resolve().is_relative_to(out), "Untrusted recovery target")
                require_file(previous[key], previous[digest])
        return previous

    teacher_file = Path(cfg["kitti_teacher"])
    data = Path(cfg["kitti_yaml"])
    require_file(teacher_file, TEACHER)
    reference = read(STREAMS)
    streams = reference["seeds"][str(job["seed"])]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with local_stack(cfg, device):
        info = data_check(data)
        model, trained, audit = load_start(job, cfg, policy, reference["states"][job["arch"]])
        check(info["names"] == model.names, "KITTI category order differs from weights")
        audit.update(job=job, generation=gen, policy=policy, gpu_uuid=cfg["gpu_uuid"],
                     workers=cfg["workers_kitti"], protocol_sha256=sha(PROTOCOL),
                     kit_data_sha256=sha(data), stream_reference_sha256=sha(STREAMS),
                     loader_seed=v3.loader_seed(protocol["randomness"]["loader_seed_base"], job["seed"]))
        if job["arm"] == "C_default" and job["stage"] != "probe":
            _check_probe(job, work, audit)
        folder = out / ("attempt-" + uuid4().hex)
        folder.mkdir()
        atomic(out / "current.json", {"folder": str(folder), "job": job})
        atomic(folder / "start.json", audit)
        torch.cuda.reset_peak_memory_stats(device)
        if job["stage"] != "S2":
            if job["stage"] == "probe":
                entry, _ = make_entry(trained, model, policy)
                check(v3.state_hash(entry.state_dict()) == v3.state_hash(trained.state_dict()),
                      "Zero-update C_default handoff failed")
                del entry
            teacher = YOLO(str(teacher_file)).model.float()
            report = phase1(model, teacher, job, cfg, folder, device, protocol, data, audit, streams)
        else:
            if job["depends"]:
                # load_start returns the same object twice for trained starts.
                # Keep the unmodified P0 for joint/restore's input reconstruction.
                if policy["entry"] == "common_keep" and model is trained:
                    model = copy.deepcopy(model)
                restore(model, job, work, audit)
            entry, details = make_entry(trained, model, policy)
            audit.update(entry_policy=policy["entry"], entry_backbone=backbone(entry),
                         entry_path=details["path_sha256"], entry_sha256=details["state_sha256"])
            atomic(folder / "handoff.json", audit)
            report = phase2(entry, job, cfg, folder, device, protocol, data, audit, streams)
        audit.update(report)
        audit["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
        if "model_path" in audit:
            audit["checkpoint_sha256"] = sha(audit["model_path"])
        audit["metrics_sha256"] = sha(audit["metrics_path"])
        require_pin(cfg, device)
    atomic(result_file, audit)
    return audit
