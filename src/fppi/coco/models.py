"""COCO detector assembly, BN controls and S1 → S2 checkpoint contracts."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from fppi.core import ROOT, atomic, generation, read, sha
from fppi.kitti.controls import configure, seed_all, state_hash

# Tensor fingerprints traced to the two original COCO C_default baselines.
# Keep experiment identity independent of host, checkpoint filename and device.
ORIGINAL_TEACHER = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
ORIGINAL_PATH = "4e62bc00235b2ec20a5953cadf7f280e34aaca5e6c85be8cdd02c2295dd9ae5d"
ORIGINAL_STARTS = {
    "effv2": (
        "fde9b28708bb948ec9c1ff84d79ea6f0334425001cf58606859e25eb820da23d",
        "e5818f4c7ee5a864c476ad8414a5968e5702cf4c30ed5c671facbda2d8878aa2",
    ),
    "mbv2": (
        "b524028d0b3191ebbe7919c9e7e1c7989b3c438a2675897c018bf5108d40df75",
        "c6b5568a1e2c01c81ce1fd435144b98ec9afd9bd728ead2efd6c7e7a8a34557d",
    ),
}
PREDECESSOR = {"B": "B", "C": "C", "C_default": "C_default", "D": "DE", "E": "DE"}


def parts(model):
    return (state_hash(model.model[:8].state_dict()), state_hash(model.model[8:].state_dict()))


def teacher(cfg):
    if not Path(cfg["teacher"]).is_file() or sha(cfg["teacher"]) != cfg["teacher_sha256"]:
        raise ValueError("COCO teacher file changed")
    net = YOLO(str(cfg["teacher"]), task="detect").model.float().eval().requires_grad_(False)
    if net.model[-1].nc != 80 or net.model[-1].reg_max != 16 or len(net.model) != 23:
        raise ValueError("Expected pinned YOLOv8n teacher")
    return net


def student(cfg, arch, T, random_path=False):
    # A new 80-class detector every time, never read a trained KITTI backbone.
    seed_all(1729)
    yaml = Path(cfg["repo"]) / "ultralytics/cfg/models/custom" / f"{arch}-yolo.yaml"
    net = DetectionModel(str(yaml), ch=3, nc=80, verbose=False).float()
    net.names = dict(T.names)
    net.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    if (
        len(net.model) != 21
        or net.model[-1].nc != 80
        or net.model[-1].reg_max != 16
        or net.stride.tolist() != [8, 16, 32]
        or T.stride.tolist() != net.stride.tolist()
    ):
        raise ValueError("Student topology incompatible with COCO teacher")
    # Preserve the original constructor RNG consumption, then restore the exact
    # pre-update tensors. CPU backends do not guarantee bitwise-identical draws.
    key = f"assets/starts/coco/{arch}_random80.pt"
    checkpoint = ROOT / key
    if sha(checkpoint) != read(ROOT / "configs/protocols/weights.json")[key]:
        raise ValueError("COCO random start file changed")
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    if parts(net) != ORIGINAL_STARTS[arch]:
        raise ValueError("COCO start does not match the historical backbone and random path")
    # Sequential slices keep their original absolute layer numbers.
    target = net.model[8:].state_dict()
    origin = T.model[10:].state_dict()
    mapping = []
    with torch.no_grad():
        for k, x in target.items():
            i, suffix = k.split(".", 1)
            src = str(int(i) + 2) + "." + suffix
            y = origin[src]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError("Shape/type mismatch: " + k)
            copy = (
                not random_path
                or ".dfl." in k
                or k.endswith(("running_mean", "running_var", "num_batches_tracked"))
            )
            if copy:
                x.copy_(y)
                if not torch.equal(x, y):
                    raise ValueError(k)
            mapping.append(dict(student=k, teacher=src, shape=list(x.shape), copied=copy))
    if set(origin) != {item["teacher"] for item in mapping}:
        raise ValueError("Extra teacher states")
    return net, mapping


def matching(zs, zt):
    """v3 confidence-weighted per-scale logit MSE and categorical DFL KL."""
    if len(zs) != 3 or len(zt) != 3:
        raise ValueError("Missing output scales")
    terms = []
    for s, t in zip(zs, zt):
        if s.shape != t.shape or t.shape[1] != 144:
            raise ValueError("Expected 64 regression + 80 class channels")
        cs, ct = s[:, 64:], t[:, 64:].detach()
        w = ct.sigmoid().amax(1, keepdim=True)
        b, _, h, l = s.shape
        ls = F.log_softmax(s[:, :64].reshape(b, 4, 16, h, l), dim=2)
        lt = F.log_softmax(t[:, :64].detach().reshape(b, 4, 16, h, l), dim=2)
        box = (lt.exp() * (lt - ls)).sum(2).mean(1, keepdim=True)
        terms.append((w * ((cs - ct).square().mean(1, keepdim=True) + box)).sum() / w.sum().clamp_min(1e-6))
    return torch.stack(terms).mean()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def reset_path(net, mapping):
    # The old random starting path is reconstructed and checked BEFORE resetting statistics.
    old = parts(net)
    permitted = set()
    for name, layer in net.model[8:].named_modules():
        if not isinstance(layer, torch.nn.BatchNorm2d):
            continue
        require(layer.track_running_stats and layer.affine, "unexpected BN")
        require(bool((layer.weight == 1).all() and (layer.bias == 0).all()), "BN affine parameters")
        for field in ("running_mean", "running_var", "num_batches_tracked"):
            permitted.add(f"{name}.{field}")
    require(len(permitted) == 90, "expected 30 path BNs")

    def untouched():
        return state_hash(net.model[8:].state_dict(), lambda k: k not in permitted)

    before = untouched()
    for layer in net.model[8:].modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.reset_running_stats()
    for row in mapping:
        if row["student"] in permitted:
            row.update(copied=False, source="default_BN")
    require(len([r for r in mapping if r.get("source") == "default_BN"]) == 90, "incomplete reset")
    require(
        [r["student"] for r in mapping if r["copied"]] == ["20.dfl.conv.weight"], "unexpected teacher tensor"
    )
    b, p = parts(net)
    require(b == old[0] and old[1] != p and untouched() == before, "changed state outside BN buffers")
    return before


def frozen_default(net):
    layers = [m for m in net.model[8:].modules() if isinstance(m, torch.nn.BatchNorm2d)]
    require(len(layers) == 30 and not any(m.training for m in layers), "unexpected path BN training")
    require(not any(p.requires_grad for p in net.model[8:].parameters()), "unfrozen prediction path")
    require(all(p.requires_grad for p in net.model[:8].parameters()), "frozen backbone tensor")
    require(
        all(
            bool(
                (m.running_mean == 0).all()
                and (m.running_var == 1).all()
                and m.num_batches_tracked.item() == 0
                and (m.weight == 1).all()
                and (m.bias == 0).all()
            )
            for m in layers
        ),
        "invalid C_default BN state",
    )


def merge_backbone(net, aligned, reference_path, expected_backbone):
    current = net.state_dict()
    require(set(current) == set(aligned), "upstream state mismatch")
    for k in current:
        if int(k.split(".")[1]) < 8:
            current[k] = aligned[k]
    net.load_state_dict(current, strict=True)
    require(parts(net) == (expected_backbone, reference_path), "incorrect supervised handoff")


@torch.no_grad()
def first_output(raw, target, loss):
    values = [float(matching([s.detach()] * 3, [t] * 3)) for s, t in zip(raw, target)]
    require(
        len(values) == 3
        and all(math.isfinite(x) for x in values)
        and sum(values) > 0
        and math.isclose(sum(values) / 3, float(loss.detach()), rel_tol=2e-5),
        "invalid output scales",
    )
    return dict(loss=float(loss.detach()), per_scale=values, p5_pct=100 * values[-1] / sum(values))


def fixed_stats(net):
    return state_hash(
        net.model[8:].state_dict(),
        lambda k: ".dfl." in k or k.endswith(("running_mean", "running_var", "num_batches_tracked")),
    )


def _restore(job, cfg, work, net, meta, smoke):
    """Except for E, supervision always begins on the full original teacher path."""
    dep = work / job["depends"]
    record = read(dep / "done.json")
    previous = record["job"]
    source = dep / "final.pt"
    require(
        previous["id"] == job["depends"]
        and previous["arm"] == PREDECESSOR[job["arm"]]
        and previous["stage"] == "S1"
        and all(previous[k] == job[k] for k in ("arch", "dataset", "seed", "source"))
        and record["generation"] == generation(cfg)
        and record["checkpoint_sha256"] == sha(source)
        and record["smoke"] == smoke,
        "Upstream stage does not match this run",
    )
    if not smoke:
        require(previous["epochs"] == 30 and record["optimizer_steps"] == 221790, "S1 incomplete")
    if previous["arm"] != "DE":
        require(
            record["path"] == read(dep / "entry.json")["entry_path"],
            "S1 path changed during frozen pre-alignment",
        )
    aligned = torch.load(source, map_location="cpu", weights_only=True)
    if job["arm"] == "E":
        net.load_state_dict(aligned, strict=True)
        require(parts(net) == (record["backbone"], record["path"]), "Incorrect retained handoff")
        meta["handoff"] = "retain_joint"
    else:
        merge_backbone(net, aligned, meta["initial_path"], record["backbone"])
        meta["handoff"] = "backbone_only_restore_full_teacher_path"
    meta["upstream"] = record["checkpoint_sha256"]


def prepare(job, cfg, work, out, *, smoke):
    """Build from the same raw start across arms, then apply only the specified intervention."""
    T = teacher(cfg)
    random_path = job["stage"] == "S1" and job["arm"] in ("C", "C_default")
    net, mapping = student(cfg, job["arch"], T, random_path)
    b0, p0 = parts(net)
    if not smoke:
        backbone, matched = ORIGINAL_STARTS[job["arch"]]
        require(
            b0 == backbone and p0 == (matched if random_path else ORIGINAL_PATH),
            "Original paired COCO initialization differs",
        )
    meta = dict(start_backbone=b0, teacher_sha256=cfg["teacher_sha256"], arm=job["arm"])
    if random_path and job["arm"] == "C_default":
        digest = reset_path(net, mapping)
        configure(net, dict(scope="backbone", path_bn="fixed"), 8)
        frozen_default(net)
        meta.update(
            original_random_path=p0,
            unmodified_path_tensors_sha256=digest,
            path_bn=dict(layers=30, mean=0, variance=1, count=0, gamma=1, beta=0, frozen=True),
        )
        # Verify S2 transfer with an out-of-band marker. This changes only a copied state dictionary.
        probe, _ = student(cfg, job["arch"], T)
        marker = net.state_dict()
        counter = next(k for k in marker if k.startswith("model.0.") and k.endswith("num_batches_tracked"))
        marker[counter] = marker[counter] + 1
        marked = state_hash({k[6:]: v for k, v in marker.items() if int(k.split(".")[1]) < 8})
        require(marked != b0, "Backbone marker failed")
        merge_backbone(probe, marker, parts(probe)[1], marked)
        meta["handoff_probe"] = True
    meta["initial_path"] = parts(net)[1]
    if job["depends"]:
        _restore(job, cfg, work, net, meta, smoke)
    meta["entry_backbone"], meta["entry_path"] = parts(net)
    atomic(out / "mapping.json", mapping)
    atomic(out / "entry.json", meta)
    return net, T, meta
