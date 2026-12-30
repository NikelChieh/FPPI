"""CPU-only integration tests for COCO data, deterministic epochs and evaluator parity."""
import os
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("pycocotools")
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from fppi.coco.data import COCOData, _rows


from fppi.coco.fixture import synthetic as fixture


class KnownBoxes(torch.nn.Module):
    def __init__(self, empty=False):
        super().__init__()
        self.empty = empty
        self.bn = torch.nn.BatchNorm2d(3)

    def forward(self, batch):
        out = torch.zeros(len(batch), 84, 10)
        out[:, :4, 0] = torch.tensor([32.0, 56.0, 32.0, 32.0])
        if not self.empty:
            out[:, 83, 0] = 0.9
        return out


class TestCOCO(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name) / "coco"
        self.work = Path(t.name) / "out"
        fixture(self.root)
        self.data = COCOData(self.root, self.work, 128, 2, 0, True)

    def test_formal_refuses_subset_and_reads_large_json(self):
        with self.assertRaises(ValueError):
            COCOData(self.root, self.work)
        p = self.work / "large.json"
        items = [{"key": "a" * 270000}, {"nested": [{"k": "值"}]}]
        p.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(list(_rows(p, "items")), items)

    def test_augmentations_and_replay(self):
        self.data.workers = int(os.environ.get("FPPI_TEST_WORKERS", "0"))

        def run(s, e, close=False):
            h = hashlib.sha256()
            batches = list(self.data.train_loader(s, e, close))
            self.assertEqual([len(b["img"]) for b in batches], [2, 2, 1])
            for b in batches:
                self.assertEqual(b["img"].dtype, torch.uint8)
                self.assertTrue(torch.all((b["bboxes"] >= 0) & (b["bboxes"] <= 1)))
                for key in ("img", "cls", "bboxes", "batch_idx"):
                    h.update(b[key].numpy().tobytes())
                h.update(str(b["im_file"]).encode())
            return h.digest()

        initial = run(1, 0)
        self.assertNotEqual(initial, run(1, 1))
        self.assertNotEqual(initial, run(2, 0))
        self.assertNotEqual(initial, run(1, 0, True))
        self.assertEqual(initial, run(1, 0))
        counts = json.loads((self.work / "train_counts.json").read_text())
        self.assertEqual(counts["crowd_filtered"], 1)
        self.assertEqual(counts["empty_retained"], 2)
        self.assertEqual(counts["class_counts"]["90"], 2)
        self.assertEqual(self.data._labels[2]["cls"].item(), 11)
        self.assertEqual(self.data._labels[0]["cls"].item(), 79)

    def test_cocoeval_parity(self):
        m = KnownBoxes()
        m.train()
        m.bn.eval()
        result = self.data.evaluate(m, "cpu")
        self.assertTrue(m.training)
        self.assertFalse(m.bn.training)
        with gzip.open(self.work / "predictions.json.gz") as f:
            rows = json.load(f)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["bbox"], [16.0, 8.0, 32.0, 32.0])
        self.assertEqual(rows[0]["category_id"], 90)
        gt = COCO(str(self.root / "annotations" / "instances_val2017.json"))
        official = COCOeval(gt, gt.loadRes(rows), "bbox")
        official.evaluate()
        official.accumulate()
        official.summarize()
        np.testing.assert_allclose(
            [result[k] for k in ("ap", "ap50", "ap75")], official.stats[:3], atol=1e-14
        )
        self.assertGreater(result["ap"], 0)
        self.assertEqual(self.data.evaluate(KnownBoxes(True), "cpu")["ap"], 0)
        self.assertFalse(any(self.root.rglob("*.npy")))
        self.assertFalse(any(self.root.rglob("*.cache")))


if __name__ == "__main__":
    unittest.main()
