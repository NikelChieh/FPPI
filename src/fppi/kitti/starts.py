"""Pinned KITTI seven-class inputs and controlled modifications of the initial state."""
from pathlib import Path

import torch

from fppi.core import read, sha
from . import controls as v3
from .policy import check

TEACHER = "bfe4864f29d6dd2e245d554b43df0cd3aa64f5a86d106412b663e0cdd71c4e53"
STARTS = {
    "effv2": "d2584464c41f76b6b3166cb2b720e80bb9cdc1d7ad3901596c10059bf01f7e53",
    "mbv2": "6bfc43880a2346737c94a633ecbb96a07a7250b6d2dbc7f7b85a3296418352ea",
}
# SHA-256 of the audited sparse overlays, tensor count and transferred parameter count.
OVERLAYS = {
    ("effv2", "imagenet"): ("7fb2dcf8d7533a86b3dbe09868d0fb94d15e1ad66fd7420824ba9e282a16087d", 762, 19836784),
    ("mbv2", "imagenet"): ("703c3d426b730ca177c6752c1e2f467bf5364330691111dbccec3605188f1273", 90, 252336),
    ("mbv2", "coco"): ("caaa4e220acd6260886ef7dccd53c0831682630d087526b4e223fe4d8729b325", 90, 252336),
}


def require_file(path, expected):
    check(Path(path).is_file() and sha(path) == expected, f"Missing or altered input: {path}")


def path_hash(model):
    return v3.state_hash(model.state_dict(), lambda k: v3.is_path(k, 8))


def inject(model, arch, source, assets):
    """Use the V3 checkpoint representation for identical A/B initial states."""
    check(model.model[-1].nc == 7, "Expected a seven-class student")
    name = f"{arch}_{source}_partial.pth"
    file = Path(assets) / name
    digest, expected_count, expected_numel = OVERLAYS[arch, source]
    require_file(file, digest)
    overlay = torch.load(file, map_location="cpu", weights_only=True)
    state = model.state_dict()
    expected_path = path_hash(model)
    params = dict(model.named_parameters())
    check(len(overlay) == expected_count, "Overlay state count changed")
    for k, val in overlay.items():
        check(k in state and 0 <= v3.layer_index(k) < 7 and val.shape == state[k].shape
              and val.dtype == state[k].dtype and torch.isfinite(val).all().item(),
              f"Invalid overlay tensor: {k}")
    count = sum(x.numel() for k, x in overlay.items() if k in params)
    check(count == expected_numel, "Unexpected transferred parameter count")
    old_hash = v3.state_hash(state, lambda k: k not in overlay)
    model.load_state_dict({**state, **overlay}, strict=True)
    loaded = model.state_dict()
    check(all(torch.equal(loaded[k], v) for k, v in overlay.items()),
          "Overlay did not load exactly")
    full_precision = v3.state_hash(model.state_dict())
    # V3 starts and supervision entry checkpoints are saved with YOLO.save (FP16).
    # Apply this round trip to BOTH A and B, before FP32 training, to keep starts paired.
    model.half().float()
    check(all(torch.isfinite(v).all().item() for v in model.state_dict().values()), "Non-finite V3 start")
    check(v3.state_hash(model.state_dict(), lambda k: k not in overlay) == old_hash
          and path_hash(model) == expected_path, "An untouched tensor changed")
    return {"base_sha256": STARTS[arch], "overlay": name, "overlay_sha256": digest,
            "copied_states": len(overlay), "copied_parameters": count,
            "merged_fp32_sha256": full_precision, "start_sha256": v3.state_hash(model.state_dict()),
            "path_sha256": expected_path, "checkpoint_precision": "V3 FP16 storage, FP32 training"}



def backbone(model):
    return v3.state_hash(model.state_dict(), lambda k: v3.is_backbone(k, 8))


def check_default(model):
    layers = [m for m in model.model[8:].modules() if isinstance(m, torch.nn.BatchNorm2d)]
    check(len(layers) == 30 and all(m.track_running_stats and not m.training for m in layers), "BN mode")
    check(not any(p.requires_grad for p in model.model[8:].parameters()), "Path is trainable")
    check(all(p.requires_grad for p in model.model[:8].parameters()), "Backbone was frozen")
    for bn in layers:
        check(bool((bn.running_mean == 0).all() and (bn.running_var == 1).all()
                   and bn.num_batches_tracked.item() == 0 and (bn.weight == 1).all()
                   and (bn.bias == 0).all()), "Expected default BN buffers and affine state")


def reset_default(model, policy):
    # Do not instantiate another network or redraw the random path.
    keys = v3.bn_state_keys(model, 8)
    check(len(keys) == 90, "Expected three running buffers in each of 30 BN layers")
    before = v3.state_hash(model.state_dict(), lambda k: k not in keys)
    for layer in model.model[8:].modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.reset_running_stats()
    v3.configure(model, policy, 8)
    check_default(model)
    check(v3.state_hash(model.state_dict(), lambda k: k not in keys) == before, "Non-BN state changed")


def load_start(job, cfg, policy, states):
    from ultralytics import YOLO

    arch = job["arch"]
    folder = Path(cfg["kitti_work"]) / arch / "starts"
    manifest = read(folder / "manifest.json")
    trained_path = folder / "trained7.pt"
    require_file(trained_path, STARTS[arch])
    check(manifest["architecture"] == arch and manifest["inputs"]["teacher_sha256"] == TEACHER
          and manifest["files"]["trained7"] == STARTS[arch] == states["trained_sha256"],
          "KITTI manifest does not describe the historical trained path")
    trained = YOLO(str(trained_path)).model.float().cpu().eval()
    check(trained.model[-1].nc == 7 and len(trained.names) == 7, "Seven-class model required")
    check(backbone(trained) == states["backbone_sha256"] == manifest["backbone_hashes"]["trained7"]
          and path_hash(trained) == states["trained_path_sha256"], "Historical start changed")
    model = trained
    audit = {"trained_sha256": STARTS[arch], "teacher_sha256": TEACHER,
             "manifest_sha256": sha(folder / "manifest.json"), "trained_path_sha256": path_hash(trained)}
    if job["source"] != "random":
        audit.update(inject(model, arch, job["source"], cfg["assets"]))
    elif policy["start"] != "trained7":
        random_path = folder / "random_matched7.pt"
        require_file(random_path, states["random_sha256"])
        check(manifest["files"]["random_matched7"] == states["random_sha256"], "Mismatched random start")
        model = YOLO(str(random_path)).model.float().cpu()
        check(trained.names == model.names and backbone(model) == backbone(trained), "Unpaired random start")
        check(path_hash(model) == states["old_path_sha256"] and
              v3.state_hash(dict(model.named_parameters())) == states["params_sha256"],
              "Mismatched random parameter state")
        keys = v3.bn_state_keys(model, 8)
        check(v3.state_hash(model.state_dict(), keys.__contains__) ==
              v3.state_hash(trained.state_dict(), keys.__contains__), "Matched BN inputs changed")
        audit.update(random_sha256=states["random_sha256"], old_path_sha256=path_hash(model),
                     params_sha256=states["params_sha256"])
        if job["arm"] == "C_default":
            reset_default(model, policy)
            check(v3.state_hash(model.state_dict()) == states["start_sha256"]
                  and path_hash(model) == states["path_sha256"], "Default BN path changed")
            audit["bn"] = dict(layers=30, mean=0, variance=1, count=0, gamma=1, beta=0, frozen=True)
    audit.update(start_sha256=v3.state_hash(model.state_dict()), path_sha256=path_hash(model),
                 backbone_sha256=backbone(model))
    return model, trained, audit
