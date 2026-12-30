"""Single-device COCO stages. Formal and CPU smoke paths use the same methods."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch
from ultralytics.utils.torch_utils import ModelEMA

from fppi.core import atomic, generation, read, sha, space
from fppi.kitti.controls import configure, seed_all, state_hash
from .data import COCOData, check_nms
from .models import (
    ORIGINAL_TEACHER,
    PREDECESSOR,
    first_output,
    fixed_stats,
    frozen_default,
    matching,
    parts,
    prepare,
    require,
    teacher,
)


def _validate_request(job, cfg, smoke):
    if job["dataset"] != "COCO":
        raise ValueError("Expected a COCO job")
    if not smoke and cfg["teacher_sha256"] != ORIGINAL_TEACHER:
        raise ValueError("Formal COCO protocol requires the pinned teacher")
    for field in ("id", "depends"):
        token = job[field]
        if token and (Path(token).name != token or token in (".", "..") or "\\" in token):
            raise ValueError("Invalid COCO job path")
    if not job["id"]:
        raise ValueError("Empty COCO job identifier")
    if job["stage"] == "eval":
        if job["arm"] != "T" or job["depends"]:
            raise ValueError("Unexpected evaluation arm")
        return
    s1 = job["stage"] == "S1"
    if (
        job["stage"] not in ("S1", "S2")
        or job["source"] != "random"
        or job["arch"] not in ("effv2", "mbv2")
        or job["seed"] not in (1, 2, 3)
        or (s1 and job["arm"] not in PREDECESSOR.values())
        or (not s1 and job["arm"] not in {"A", *PREDECESSOR})
        or bool(job["depends"]) != (not s1 and job["arm"] != "A")
        or job["epochs"] < 1
        or (not smoke and job["epochs"] != (30 if s1 else 50))
    ):
        raise ValueError("Invalid COCO stage, arm, seed, upstream or budget")


def paired_check(work, relative, expected):
    """Publish each reference once, including when two workers start concurrently."""
    dest = work / "coco_pairing" / relative
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, encoding="utf-8", delete=False) as handle:
            json.dump(expected, handle, allow_nan=False)
            name = handle.name
        try:
            os.link(name, dest)
        except FileExistsError:
            pass
        finally:
            Path(name).unlink(missing_ok=True)
    if read(dest) != expected:
        raise RuntimeError("Paired states or input stream differ: " + str(dest))


def _key(job, ep):
    return f"{job['stage']}_seed{job['seed']}_ep{ep+1}.json"


def _references(cfg, job):
    """An explicit historical stream directory is strict: every epoch must be present."""
    if not cfg.get("coco_references"):
        return None
    records = []
    for ep in range(job["epochs"]):
        part = read(Path(cfg["coco_references"]) / _key(job, ep))
        require(len(part) == 3, "Expected first three input signatures per epoch")
        records.extend(part)
    return records


def save(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def supervised_optimizer(net):
    bias, decay, norm = [], [], []
    for module in net.modules():
        for name, p in module.named_parameters(recurse=False):
            if p.requires_grad:
                (
                    bias if "bias" in name else norm if isinstance(module, torch.nn.BatchNorm2d) else decay
                ).append(p)
    return torch.optim.AdamW(
        [dict(params=bias), dict(params=decay, weight_decay=0.0005), dict(params=norm)],
        lr=0.000909,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )


def lr_step(opt, ep, ni, nb):
    nw = max(3 * nb, 100)
    warm = min(ni / nw, 1.0)
    lr = 0.000909 * ((1 - ep / 50) * 0.99 + 0.01) * warm
    for g in opt.param_groups:
        g["lr"] = lr
    return max(1, round(1 + 3 * warm))


def fingerprint_batch(batch, epoch, i):
    return dict(
        epoch=epoch + 1,
        batch=i,
        images=[Path(p).name for p in batch["im_file"]],
        sha256=hashlib.sha256(batch["img"].contiguous().numpy().tobytes()).hexdigest(),
    )


def _metric(data, net, device):
    values = data.evaluate(net.eval(), device)
    for k in ("ap", "ap50", "ap75"):
        if not 0 <= float(values[k]) <= 1:
            raise ValueError(f"Invalid {k} from COCOeval")
    return {k: float(values[k]) for k in ("ap", "ap50", "ap75")}


def run(job, cfg, work, device, *, smoke=False, interrupt_epoch=None):
    _validate_request(job, cfg, smoke)
    device = torch.device(device)
    work = Path(work)
    out = work / job["id"]
    out.mkdir(parents=True, exist_ok=True)
    if smoke and device.type != "cpu":
        raise ValueError("Tiny fixtures are CPU checks only")
    if not smoke and device.type != "cuda":
        raise ValueError("Formal execution requires the reserved device")
    check_nms(device)
    if not smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data = COCOData(
        Path(cfg["coco_root"]),
        out,
        imgsz=128 if smoke else 640,
        batch=2 if smoke else 16,
        workers=0 if smoke else cfg["workers_coco"],
        smoke=smoke,
    )
    gen = generation(cfg)
    if job["stage"] == "eval":
        T = teacher(cfg)
        if T.names != data.names:
            raise ValueError("Category names differ")
        start = time.monotonic()
        scores = _metric(data, T.to(device), device)
        if not smoke and scores["ap"] <= 0:
            raise ValueError("Teacher AP invalid. Check decoding and class mapping")
        return dict(
            **scores,
            threshold=0.75 * scores["ap"],
            seconds=time.monotonic() - start,
            teacher_sha256=cfg["teacher_sha256"],
            smoke=smoke,
        )
    net, T, entry = prepare(job, cfg, work, out, smoke=smoke)
    if T.names != data.names:
        raise ValueError("COCO category mapping mismatch")
    s1 = job["stage"] == "S1"
    joint = job["arm"] == "DE"
    epochs = job["epochs"]
    if not smoke:
        paired_check(work, job["arch"] + "_b0.json", entry["start_backbone"])
        name = {"C_default": "default_bn", "C": "random"}.get(job["arm"], "p0") if s1 else "p0"
        paired_check(work, job["arch"] + "_" + name + ".json", entry["initial_path"])
        if job["arm"] in ("D", "E"):
            paired_check(work, job["depends"] + "_backbone.json", entry["entry_backbone"])
    references = _references(cfg, job)
    net.to(device)
    invariant = fixed_stats(net)
    if s1:
        teacher_hash = state_hash(T.state_dict())
        T.to(device).eval()
        T.model[-1].training = True
        policy = dict(scope="all" if joint else "backbone", path_bn="fixed")
        configure(net, policy, 8)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.001, weight_decay=1e-4)
        ema = None
    else:
        del T
        for k, p in net.named_parameters():
            p.requires_grad_(".dfl." not in k)
        opt = supervised_optimizer(net)
        ema = ModelEMA(net)
    seed_all(job["seed"])
    last = out / "resume.pt"
    if not smoke:
        space(out, cfg)
    first, steps, prev_update, elapsed = 0, 0, -1, 0.0
    history, inputs = [], []
    schedule = None
    timing_gaps = []
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["job"] != job or ck["generation"] != gen or ck["entry"] != entry or ck["smoke"] != smoke:
            raise RuntimeError("Stale or incompatible recovery state")
        first = ck["epoch"]
        require(1 <= first <= epochs and len(ck["history"]) == first + int(not s1), "Bad recovery epoch")
        history, inputs = ck["history"], ck["inputs"]
        steps, prev_update, elapsed = ck["steps"], ck["prev"], ck["elapsed"]
        timing_gaps = ck.get("timing_gaps", [])
        commit = out / "epoch_commit.json"
        saved = read(commit) if commit.exists() else {}
        if saved.get("epoch") == first:
            elapsed = history[-1]["seconds"] = saved["elapsed"]
        else:
            timing_gaps.append(first)
            atomic(out / "timing_warning.json", dict(missing_final_save_seconds=timing_gaps))
        atomic(out / "history.json", history)
        atomic(out / "inputs.json", inputs)
        net.load_state_dict(ck["model"], strict=True)
        if s1:
            schedule = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=0.001, total_steps=ck["nb"] * epochs, pct_start=0.1
            )
            schedule.load_state_dict(ck["schedule"])
        else:
            ema.ema.load_state_dict(ck["ema"], strict=True)
            ema.updates = steps
        opt.load_state_dict(ck["opt"])
        for k, p in net.named_parameters():
            if k in ck["grads"]:
                p.grad = ck["grads"][k].to(device)
        del ck
    elif not s1:
        history.append(dict(epoch=0, seconds=0.0, **_metric(data, ema.ema, device)))
        atomic(out / "history.json", history)

    require(
        (references is None or inputs == references[: 3 * first])
        and (not s1 or joint or parts(net)[1] == entry["entry_path"]),
        "bad recovery input or frozen path",
    )
    if first and (not smoke or len(inputs) == 3 * first):
        require(len(inputs) == 3 * first, "incomplete recovery audit")
        for previous in range(first):
            paired_check(work, _key(job, previous), inputs[3 * previous : 3 * previous + 3])
    for ep in range(first, epochs):
        space(out, cfg)
        start = time.monotonic()
        # Fixed epoch streams permit reproducible restarts, including stochastic depth.
        seed_all(job["seed"] + 1000003 * ep)
        loader = data.train_loader(job["seed"], ep, not s1 and ep >= 40)
        nb = len(loader)
        if not smoke and nb != 7393:
            raise RuntimeError(f"Expected ceil(118287/16) batches, got {nb}")
        if s1:
            configure(net, policy, 8)
            if job["arm"] == "C_default":
                frozen_default(net)
            if schedule is None:
                schedule = torch.optim.lr_scheduler.OneCycleLR(
                    opt, max_lr=0.001, total_steps=nb * epochs, pct_start=0.1
                )
        else:
            net.train()
        running = 0.0
        clipped = 0
        preclip = None
        before = steps
        for i, batch in enumerate(loader):
            if i < 3:
                inputs.append(fingerprint_batch(batch, ep, i))
                if references is not None:
                    require(inputs[-1] == references[3 * ep + i], f"Historical input differs at {ep+1}/{i+1}")
                if i == 2:
                    paired_check(work, _key(job, ep), inputs[-3:])
                    atomic(out / "paired.json", dict(epoch=ep + 1, verified=len(inputs), latest=inputs[-3:],
                           historical=references is not None))
                    if references is not None:
                        print("VERIFIED historical inputs", job["id"], ep + 1, len(inputs), flush=True)
            images = batch["img"].to(device, non_blocking=True).float().div_(255.0)
            n = ep * nb + i
            if s1:
                with torch.no_grad():
                    target = T(images)
                outputs = net(images)
                loss = matching(outputs, target)
                if n == 0:
                    initial = first_output(outputs, target, loss)
                del outputs
                acc = 1
            else:
                acc = lr_step(opt, ep, n, nb)
                labels = {k: batch[k].to(device, non_blocking=True) for k in ("batch_idx", "cls", "bboxes")}
                loss = net(dict(img=images, **labels))[0].sum()
            if not torch.isfinite(loss):
                raise FloatingPointError((ep, i))
            loss.backward()
            running += float(loss.detach())
            if i == 0 and ep == 0:
                grad = sum(
                    float(p.grad.detach().abs().sum())
                    for p in net.model[:8].parameters()
                    if p.grad is not None
                )
                if not math.isfinite(grad) or grad <= 0:
                    raise RuntimeError("Backbone gradient invalid")
                if s1 and not joint and any(p.grad is not None for p in net.model[8:].parameters()):
                    raise RuntimeError("Frozen path has gradients")
            if s1 or n - prev_update >= acc:
                preclip = float(
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
                )
                clipped += int(preclip > 10)
                if s1 and n == 0:
                    require(
                        preclip > 0 and parts(net)[1] == entry["entry_path"],
                        "gradient or frozen path invalid",
                    )
                    key = "network_preclip_l2" if joint else "backbone_preclip_l2"
                    initial.update({key: preclip}, batch_sha256=inputs[0]["sha256"], optimizer_steps=0)
                    atomic(out / "before_update.json", initial)
                    print("BEFORE UPDATE", initial, flush=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
                prev_update = n
                if s1:
                    schedule.step()
                else:
                    ema.update(net)
            if i % 128 == 0:
                space(out, cfg)
            if i in (0, 2, 10, 50) or i % 500 == 0 or i + 1 == nb:
                frozen = (parts(net)[1] == entry["entry_path"]) if s1 and not joint else None
                require(frozen is not False, "prediction path changed")
                progress = dict(
                    at=time.strftime("%Y-%m-%d %H:%M:%S %z"),
                    epoch=ep + 1,
                    batch=i + 1,
                    batches=nb,
                    loss=float(loss.detach()),
                    optimizer_steps=steps,
                    verified_inputs=len(inputs),
                    latest_preclip_l2=preclip,
                    clipped_this_epoch=clipped,
                    path_frozen=frozen,
                )
                if n == 0 and s1:
                    require(parts(net)[0] != entry["entry_backbone"], "no backbone update")
                atomic(out / "progress.json", progress)
                print(job["id"], ep + 1, i + 1, nb, "loss", float(loss.detach()), flush=True)
        if i + 1 != nb:
            raise ValueError("DataLoader stopped early")
        if s1:
            if fixed_stats(net) != invariant or (not joint and parts(net)[1] != entry["entry_path"]):
                raise RuntimeError("Frozen states changed")
            values = {}
        else:
            values = _metric(data, ema.ema, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if s1 and state_hash(T.state_dict()) != teacher_hash:
            raise RuntimeError("Teacher state changed")
        record = dict(
            epoch=ep + 1,
            batches=nb,
            optimizer_steps=steps - before,
            total_steps=steps,
            last_batch=len(images),
            lr=float(opt.param_groups[0]["lr"]),
            accumulate=acc,
            loss=running / nb,
            clip_count=clipped,
            loader_seed=6148914691236517205 + job["seed"] - 1 + 1000003 * ep,
            **values,
        )
        history.append(record)
        space(out, cfg)
        record["seconds"] = elapsed + time.monotonic() - start
        # Epoch-boundary recovery also preserves unstepped accumulated gradients.
        snapshot = dict(
            job=job,
            generation=gen,
            epoch=ep + 1,
            nb=nb,
            steps=steps,
            entry=entry,
            smoke=smoke,
            elapsed=record["seconds"],
            history=history,
            inputs=inputs,
            prev=prev_update,
            timing_gaps=timing_gaps,
            model=net.state_dict(),
            opt=opt.state_dict(),
            grads={k: p.grad for k, p in net.named_parameters() if p.grad is not None},
            schedule={k: v for k, v in schedule.state_dict().items() if not callable(v)}
            if schedule
            else None,
            ema=ema.ema.state_dict() if ema else None,
        )
        save(last, snapshot)
        del snapshot
        elapsed += time.monotonic() - start
        record["seconds"] = elapsed
        atomic(out / "epoch_commit.json", dict(epoch=ep + 1, elapsed=elapsed))
        atomic(out / "inputs.json", inputs)
        atomic(out / "history.json", history)
        print(job["id"], record, flush=True)
        if interrupt_epoch == ep + 1 and smoke:
            raise InterruptedError("simulated loss of session")
    require(references is None or inputs == references, "unmatched final training streams")
    if not smoke:
        require(len(inputs) == 3 * epochs, "incomplete batch audit")
        if s1:
            require(steps == 221790, "S1 incomplete")
    b, p = parts(net)
    if s1:
        require(fixed_stats(net) == invariant and (joint or p == entry["entry_path"]), "S1 invariant failed")
    if b == entry["entry_backbone"] or (joint and p == entry["entry_path"]):
        raise RuntimeError("Requested update did not occur")
    final = out / "final.pt"
    save(final, (net if s1 else ema.ema).state_dict())
    final_b, final_p = (b, p) if s1 else parts(ema.ema)
    return dict(
        entry=entry,
        verified_input_batches=len(inputs),
        historical_input_batches=len(inputs) if references is not None else 0,
        seconds=elapsed,
        history=history,
        model_path=str(final),
        checkpoint_sha256=sha(final),
        backbone=final_b,
        path=final_p,
        optimizer_steps=steps,
        metrics_path=str(out / "history.json"),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
        input_audit=str(out / "inputs.json"),
        smoke=smoke,
        timing_gaps=timing_gaps,
    )
