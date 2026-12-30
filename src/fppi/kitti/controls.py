"""V3 numerical primitives; seeded loaders stay distinct from COCO's per-epoch generator."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .seeded_loader import build_seeded_train_loader, loader_seed


def state_hash(state, predicate=lambda key: True):
    h = hashlib.sha256()
    for key in sorted(state):
        if predicate(key):
            value = state[key].detach().cpu().contiguous()
            h.update(key.encode())
            h.update(str((tuple(value.shape), value.dtype)).encode())
            h.update(value.numpy().tobytes())
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def layer_index(key):
    match = re.match(r"model\.(\d+)\.", key)
    return int(match.group(1)) if match else -1


def is_backbone(key, n_bb):
    return 0 <= layer_index(key) < n_bb


def is_path(key, n_bb):
    return layer_index(key) >= n_bb


def classifier_keys(model):
    index = len(model.model) - 1
    keys = [key for key in model.state_dict()
            if re.fullmatch(rf"model\.{index}\.cv3\.\d+\.2\.(weight|bias)", key)]
    if len(keys) != 6:
        raise ValueError(f"Expected six terminal classification tensors, got {keys}")
    return set(keys)


def bn_state_keys(model, n_bb):
    result = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and is_path(name + ".", n_bb):
            for suffix in ("running_mean", "running_var", "num_batches_tracked"):
                if getattr(module, suffix, None) is not None:
                    result.add(name + "." + suffix)
    return result


def build_phase1_loader(data_yaml, cfg, seed, protocol):
    """Preserve the historical Phase 1 dataset and augmentation; seed its loader."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG

    info = check_det_dataset(str(data_yaml), autodownload=False)
    args = get_cfg(DEFAULT_CFG)
    args.imgsz = cfg["imgsz"]
    args.data = str(data_yaml)
    dataset = build_yolo_dataset(args, info["train"], cfg["batch"], info,
                                 mode="train", rect=False, stride=32)
    return build_seeded_train_loader(dataset, cfg["batch"], cfg["workers"], seed,
                                     protocol["randomness"]["loader_seed_base"])


def make_seeded_trainer(protocol):
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    class SeededDetectionTrainer(DetectionTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seeded_input_audit = []

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            if rank != -1:
                raise RuntimeError("Independent-seed protocol requires one device")
            with torch_distributed_zero_first(rank):
                dataset = self.build_dataset(dataset_path, mode, batch_size)
            if getattr(dataset, "rect", False):
                LOGGER.warning("rect=True disables shuffle; unsupported by this protocol")
                raise ValueError("Training dataset unexpectedly uses rectangular batches")
            return build_seeded_train_loader(
                dataset, batch_size, self.args.workers, int(self.args.seed),
                protocol["randomness"]["loader_seed_base"],
                drop_last=bool(self.args.compile),
            )

        def preprocess_batch(self, batch):
            if self.epoch == 0 and len(self.seeded_input_audit) < protocol["randomness"][
                    "phase2_input_audit_batches"]:
                self.seeded_input_audit.append({
                    "batch": len(self.seeded_input_audit),
                    "image_sha256": hashlib.sha256(batch["img"].numpy().tobytes()).hexdigest(),
                    "image_paths": [str(value) for value in batch.get("im_file", [])],
                })
            return super().preprocess_batch(batch)

    return SeededDetectionTrainer


def save_model(YOLO, yaml_path, model, target):
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    wrapper = YOLO(str(yaml_path), task="detect")
    wrapper.model = copy.deepcopy(model).cpu().eval()
    wrapper.save(str(target))


def new_model(DetectionModel, yaml_data, nc, teacher_names):
    cfg = copy.deepcopy(yaml_data)
    cfg["nc"] = nc
    model = DetectionModel(cfg, ch=3, nc=nc, verbose=False).float()
    model.names = {i: teacher_names[i] if i < 7 else "unused_channel" for i in range(nc)}
    return model


def copy_trained_path(student, teacher, n_bb, n_teacher):
    """Match historical relative-layer mapping, including its scalar exclusion."""
    teacher_rel = {}
    for key, value in teacher.state_dict().items():
        match = re.match(r"model\.(\d+)\.(.+)", key)
        if match and int(match.group(1)) >= n_teacher and value.numel() > 1:
            teacher_rel[(int(match.group(1)) - n_teacher, match.group(2))] = value
    sd = student.state_dict()
    copied, incompatible = [], []
    for key, value in sd.items():
        match = re.match(r"model\.(\d+)\.(.+)", key)
        if not match or int(match.group(1)) < n_bb:
            continue
        source = teacher_rel.get((int(match.group(1)) - n_bb, match.group(2)))
        if source is not None:
            if source.shape == value.shape:
                sd[key] = source.detach().clone()
                copied.append(key)
            else:
                incompatible.append(key)
    student.load_state_dict(sd)
    return {"copied": copied, "incompatible": incompatible,
            "scalar_exclusion_matches_historical_builder": True}


class Capture:
    def __init__(self, module, pre=False):
        self.value = None
        def hook(_, inputs, output=None):
            value = inputs[0] if pre else output
            self.value = list(value) if isinstance(value, (list, tuple)) else value
        self.handle = module.register_forward_pre_hook(hook) if pre else module.register_forward_hook(hook)

    def remove(self):
        self.handle.remove()


def configure(model, arm, n_bb):
    head_index = len(model.model) - 1
    for key, parameter in model.named_parameters():
        idx = layer_index(key)
        update = (idx < n_bb if arm["scope"] == "backbone" else
                  idx < head_index if arm["scope"] == "backbone_neck" else True)
        # DFL is an integral operator, not a learned convolution, in this fork.
        parameter.requires_grad_(update and ".dfl." not in key)
    model.train()
    for idx, module in enumerate(model.model):
        if idx >= n_bb and (arm["scope"] == "backbone" or arm["path_bn"] == "fixed"):
            module.eval()
        if arm["scope"] == "backbone_neck" and idx == head_index:
            module.eval()
    model.model[-1].training = True  # Only the container: raw output, no BN state update.


def output_loss(student_outputs, teacher_outputs, reg_max, weighting):
    cls_terms, box_terms = [], []
    if len(student_outputs) != 3 or len(teacher_outputs) != 3:
        raise ValueError("Expected three aligned detection scales")
    for zs, zt in zip(student_outputs, teacher_outputs):
        zt = zt.detach()
        ds, cs = zs[:, :4*reg_max], zs[:, 4*reg_max:]
        dt, ct = zt[:, :4*reg_max], zt[:, 4*reg_max:]
        if ct.shape[1] != 7 or cs.shape[1] != 7:
            raise ValueError("This protocol requires exactly seven classes on both sides")
        weights = ct.sigmoid().amax(dim=1, keepdim=True)
        if weighting == "uniform":
            weights = torch.ones_like(weights)
        elif weighting != "confidence":
            raise ValueError(weighting)
        denominator = weights.sum().clamp_min(1e-6)
        cls_terms.append((weights * (cs - ct).square().mean(1, keepdim=True)).sum() / denominator)
        b, _, h, w = ds.shape
        log_s = F.log_softmax(ds.reshape(b, 4, reg_max, h, w), dim=2)
        log_t = F.log_softmax(dt.reshape(b, 4, reg_max, h, w), dim=2)
        kl = (log_t.exp() * (log_t - log_s)).sum(2).mean(1, keepdim=True)
        box_terms.append((weights * kl).sum() / denominator)
    return torch.stack(cls_terms).mean(), torch.stack(box_terms).mean()


class Objective:
    def __init__(self, student, teacher, arm, arch, protocol):
        self.student, self.teacher, self.arm = student, teacher, arm
        self.handles = []
        self.student_out = self.add(student.model[-1])
        self.teacher_out = self.add(teacher.model[-1])
        self.head_input = self.add(student.model[-1], pre=True)
        self.student_features = [self.add(student.model[idx]) for idx in arch["interface"]]
        self.teacher_features = [self.add(teacher.model[idx]) for idx in protocol["teacher_interface"]]
        self.lens = None
        if arm["objective"] == "head_input_output":
            self.lens = copy.deepcopy(teacher.model[-1]).eval().requires_grad_(False)
            self.lens.training = True

    def add(self, module, pre=False):
        capture = Capture(module, pre)
        self.handles.append(capture)
        return capture

    def forward(self, images, phase1, batch=None):
        if self.arm["objective"] != "gt":
            self.teacher.eval()
            self.teacher.model[-1].training = True
            with torch.no_grad():
                self.teacher(images)
        self.student(images)
        gt_loss = None
        if self.arm["objective"] in {"gt", "gt_kd"}:
            if batch is None:
                raise ValueError("GT controls require annotated training batches")
            moved = {key: value.to(images.device, non_blocking=True) if isinstance(value, torch.Tensor)
                     else value for key, value in batch.items()}
            moved["img"] = images
            self.student.args = SimpleNamespace(**{key: phase1[key] for key in ("box", "cls", "dfl")})
            components, _ = self.student.loss(moved, preds=self.student_out.value)
            gt_loss = components.sum() / images.shape[0]
            if self.arm["objective"] == "gt":
                return gt_loss, {"gt": float(gt_loss.detach())}
        if self.arm["objective"] == "feature":
            losses = []
            for s, t in zip(self.student_features, self.teacher_features):
                if s.value.shape != t.value.shape:
                    raise ValueError("Feature control requires already compatible shapes")
                losses.append(F.mse_loss(s.value, t.value.detach()))
            loss = torch.stack(losses).mean()
            return loss, {"feature": float(loss.detach())}
        outputs = self.student_out.value
        if self.lens is not None:
            # A new list prevents Detect.forward from replacing captured feature entries.
            outputs = self.lens(list(self.head_input.value))
        cls, box = output_loss(outputs, self.teacher_out.value,
                               self.teacher.model[-1].reg_max, self.arm["weighting"])
        loss = self.arm.get("lambda_cls", phase1["lambda_cls"]) * cls + self.arm.get(
            "lambda_box", phase1["lambda_box"]) * box
        if gt_loss is not None:
            loss = phase1["lambda_gt"] * gt_loss + phase1["lambda_kd"] * loss
        components = {"cls": float(cls.detach()), "box": float(box.detach())}
        if gt_loss is not None:
            components["gt"] = float(gt_loss.detach())
        return loss, components

    def close(self):
        for capture in self.handles:
            capture.remove()


def make_entry(DetectionModel, base_entry, source, policy, n_bb):
    if policy not in {"native_keep", "common_keep"}:
        raise ValueError(f"Unsupported seven-class entry policy: {policy}")
    model = new_model(DetectionModel, base_entry.yaml, 7, base_entry.names)
    sd = {key: value.clone() for key, value in base_entry.state_dict().items()}
    terminals = classifier_keys(model)
    source_sd = source.state_dict()
    loaded = []
    for key, target in sd.items():
        take = is_backbone(key, n_bb) if policy == "common_keep" else True
        if take:
            if key not in source_sd or source_sd[key].shape != target.shape:
                raise ValueError(f"Missing entry tensor: {key}")
            sd[key] = source_sd[key].clone()
            loaded.append(key)
    model.load_state_dict(sd)
    return model, {"policy": policy, "loaded_from_phase1": loaded,
                   "classifier_keys": sorted(terminals), "state_sha256": state_hash(sd),
                   "path_sha256": state_hash(sd, lambda k: is_path(k, n_bb)),
                   "classification_sha256": state_hash(sd, terminals.__contains__)}
