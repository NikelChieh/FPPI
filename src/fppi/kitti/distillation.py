"""Direct and cross-head KD from the paper's continual-distillation experiments."""

from contextlib import contextmanager
from unittest.mock import patch
import torch

from . import controls


class KDContext:
    def __init__(self, student, teacher, method, lambda_cls, lambda_box):
        self.student = student
        self.teacher = teacher.eval().requires_grad_(False)
        self.teacher_state_sha256 = controls.state_hash(self.teacher.state_dict())
        self.method = method
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        self.head = student.model[-1]
        self.teacher_head = teacher.model[-1]
        self.teacher_head.training = True  # raw outputs; child BN modules remain in eval mode
        self.taps = {}
        self.raw = None
        self.handles = []
        self.batches = 0
        self.cls_sum = 0.0
        self.box_sum = 0.0
        def capture_raw(_module, _inputs, output):
            self.raw = output
        self.handles.append(self.head.register_forward_hook(capture_raw))
        if method == "cross":
            for branch in ("cv2", "cv3"):
                for level, tower in enumerate(getattr(self.head, branch)):
                    if len(tower) != 3 or len(getattr(self.teacher_head, branch)[level]) != 3:
                        raise ValueError("CrossKD requires two hidden blocks and one terminal layer")
                    key = (branch, level)

                    def capture(_module, _inputs, output, *, key=key):
                        self.taps[key] = output

                    self.handles.append(tower[0].register_forward_hook(capture))

    def predictions(self, student_raw):
        if self.method == "direct":
            return student_raw
        if len(self.taps) != 6:
            raise RuntimeError(f"Missing student Detect taps: {sorted(self.taps)}")
        cross = []
        for level in range(3):
            branch_outputs = []
            for branch in ("cv2", "cv3"):
                value = self.taps[(branch, level)]
                for block in list(getattr(self.teacher_head, branch)[level])[1:]:
                    value = block(value)
                branch_outputs.append(value)
            cross.append(torch.cat(branch_outputs, dim=1))
        self.taps.clear()
        return cross

    def loss(self, batch, student_raw):
        with torch.no_grad():
            target = self.teacher(batch["img"])
        predictions = self.predictions(student_raw)
        if not isinstance(target, list) or not isinstance(predictions, list):
            raise TypeError("Expected raw three-scale Detect outputs")
        if len(target) != 3 or any(a.shape != b.shape for a, b in zip(predictions, target)):
            raise ValueError("Teacher and KD prediction shapes differ")
        cls, box = controls.output_loss(
            predictions, target, self.teacher_head.reg_max, "confidence"
        )
        if not torch.isfinite(cls + box):
            raise FloatingPointError("Nonfinite KD loss")
        self.batches += 1
        self.cls_sum += float(cls.detach())
        self.box_sum += float(box.detach())
        self.raw = None
        return self.lambda_cls * cls + self.lambda_box * box

    def report(self):
        if controls.state_hash(self.teacher.state_dict()) != self.teacher_state_sha256:
            raise AssertionError("Teacher parameters or running state changed")
        return {"method": self.method, "batches": self.batches,
                "mean_kd_cls": self.cls_sum / max(self.batches, 1),
                "mean_kd_box": self.box_sum / max(self.batches, 1),
                "lambda_cls": self.lambda_cls, "lambda_box": self.lambda_box,
                "teacher_state_sha256": self.teacher_state_sha256}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@contextmanager
def online_loss(context):
    """Expose KD only to this trainer's model, never to the validation EMA."""
    from ultralytics.nn.tasks import DetectionModel
    native = DetectionModel.loss

    def loss(model, batch, preds=None):
        native_loss, items = native(model, batch, preds)
        if model is not context.student:
            return native_loss, items
        raw = preds if preds is not None else context.raw
        if raw is None:
            raise RuntimeError("Student raw predictions were not captured")
        kd = context.loss(batch, raw)
        return native_loss.sum() + batch["img"].shape[0] * kd, items

    try:
        with patch.object(DetectionModel, "loss", loss):
            yield
    finally:
        context.close()
