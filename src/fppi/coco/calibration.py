"""One real-size COCO step per selected training mode. Never commit results as a job."""
import time
import gc
from pathlib import Path
import torch
from fppi.core import atomic
from fppi.kitti.controls import configure
from .models import teacher, student, matching, fixed_stats, parts, reset_path, frozen_default
from .runner import supervised_optimizer
from .data import COCOData, check_nms
from ultralytics.utils.torch_utils import ModelEMA


def calibrate(cfg, out, device, arch):
    device = torch.device(device)
    if device.type != "cuda" or arch not in ("effv2", "mbv2"):
        raise ValueError("Calibration needs the reserved GPU and a supported backbone")
    check_nms(device)
    out = Path(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = COCOData(Path(cfg["coco_root"]), out, workers=cfg["workers_coco"])
    data_start = time.monotonic()
    loader = data.train_loader(1, 0, False)
    it = iter(loader)
    batch = next(it)
    del it, loader
    if list(batch["img"].shape) != [16, 3, 640, 640]:
        raise ValueError("Calibration requires the formal shape")
    report = dict(arch=arch, load_seconds=time.monotonic() - data_start, steps=[], formal=False)
    for mode in ("B", "C", "C_default", "DE", "supervised"):
        net_t = teacher(cfg)
        net, mapping = student(cfg, arch, net_t, random_path=(mode in ("C", "C_default")))
        if mode == "C_default":
            reset_path(net, mapping)
        torch.cuda.reset_peak_memory_stats(device)
        net.to(device)
        x = batch["img"].to(device).float() / 255.0
        b, p = parts(net)
        bb = next(net.model[:8].parameters())
        first_weight = bb.detach().clone()
        torch.cuda.synchronize(device)
        begin = time.monotonic()
        before = fixed_stats(net)
        if mode == "supervised":
            del net_t
            net.train()
            for k, v in net.named_parameters():
                v.requires_grad_(".dfl." not in k)
            opt = supervised_optimizer(net)
            ema = ModelEMA(net)
            labels = {k: batch[k].to(device) for k in ("batch_idx", "cls", "bboxes")}
            loss = net(dict(img=x, **labels))[0].sum()
        else:
            configure(net, dict(scope="all" if mode == "DE" else "backbone", path_bn="fixed"), 8)
            if mode == "C_default":
                frozen_default(net)
            opt = torch.optim.AdamW(
                [v for v in net.parameters() if v.requires_grad], lr=0.001, weight_decay=0.0001
            )
            net_t.to(device).eval()
            net_t.model[-1].training = True
            with torch.no_grad():
                target = net_t(x)
            loss = matching(net(x), target)
        loss.backward()
        if bb.grad is None or not torch.isfinite(bb.grad).all() or float(bb.grad.abs().sum()) <= 0:
            raise RuntimeError("Invalid input-layer gradients")
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()
        if mode == "supervised":
            ema.update(net)
            del ema, labels, v
        else:
            if before != fixed_stats(net):
                raise ValueError("BN state drift")
            del net_t, target
        torch.cuda.synchronize(device)
        step_seconds = time.monotonic() - begin
        b2, p2 = parts(net)
        if torch.equal(first_weight, bb):
            raise RuntimeError("Input convolution did not update")
        if not torch.isfinite(loss) or b2 == b or (p2 == p) != (mode in ("B", "C", "C_default")):
            raise RuntimeError("Calibration failed: " + mode)
        report["steps"].append(
            dict(
                mode=mode,
                diagnostic_seconds=step_seconds,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                loss=float(loss.detach()),
                grad_norm=float(norm),
                peak_bytes=torch.cuda.max_memory_allocated(device),
            )
        )
        atomic(out / "calibration.json", report)
        del opt, net, loss, x, bb, first_weight
        gc.collect()
        torch.cuda.empty_cache()
    return report
