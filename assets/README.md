# FPPI Release Assets and Weight Manifests

The checksum ledger in [`configs/protocols/weights.json`](../configs/protocols/weights.json) pins SHA-256 digests for all 11 model weight files used across the COCO and KITTI suites. Offline paper reproduction (`fppi reproduce`) never reads model weights or datasets; training preflight (`fppi check`) enforces exact SHA-256 matches for every asset required by the selected suite.

## Installing the Release Asset Bundle (`v1.0.0`)

Because binary checkpoints (`269.58 MiB` compressed, `299.10 MiB` unpacked) are omitted from git history, fetch the matching release archive into `assets/`:

```bash
# Download fppi-v1.0.0-assets.tar.gz + .sha256 from GitHub Releases and verify
python scripts/fetch_assets.py --download

# Or unpack an already-downloaded archive with path-traversal checks
python scripts/fetch_assets.py --unpack /path/to/fppi-v1.0.0-assets.tar.gz

# Verify currently unpacked files in assets/
python scripts/fetch_assets.py --verify
python -m fppi check --suite ALL --assets-only
```

## Bundle Contents (11 Checkpoints + 2 KITTI Start Manifests)

| Path under `assets/` | Role | Upstream / License Notes |
|---|---|---|
| `teachers/yolov8n.pt` | Official COCO 80-class YOLOv8n teacher checkpoint (`f59b3d83...`) | Ultralytics AGPL-3.0 |
| `teachers/kitti_teacher7.pt` | 7-class KITTI target-domain YOLOv8n teacher | AGPL-3.0 + KITTI CC BY-NC-SA 3.0 |
| `starts/effv2/starts/trained7.pt`, `manifest.json` | EfficientNetV2-S shared 7-class warm/paired KITTI start & metadata | AGPL-3.0 + KITTI CC BY-NC-SA 3.0 |
| `starts/mbv2/starts/trained7.pt`, `manifest.json` | MobileNetV2 shared 7-class warm/paired KITTI start & metadata | AGPL-3.0 + KITTI CC BY-NC-SA 3.0 |
| `starts/effv2/starts/random_matched7.pt` | EfficientNetV2-S matched-backbone / teacher-BN random start (7 classes) | AGPL-3.0 + KITTI CC BY-NC-SA 3.0 |
| `starts/mbv2/starts/random_matched7.pt` | MobileNetV2 matched-backbone / teacher-BN random start (7 classes) | AGPL-3.0 + KITTI CC BY-NC-SA 3.0 |
| `starts/coco/effv2_random80.pt` | EfficientNetV2-S pinned 80-class COCO initial state | Ultralytics-derived AGPL-3.0 |
| `starts/coco/mbv2_random80.pt` | MobileNetV2 pinned 80-class COCO initial state | Ultralytics-derived AGPL-3.0 |
| `partial/effv2_imagenet_partial.pth` | EfficientNetV2-S ImageNet partial backbone weights (`P3`) | TorchVision BSD-3-Clause + ImageNet terms |
| `partial/mbv2_imagenet_partial.pth` | MobileNetV2 ImageNet partial backbone weights (`P4`) | TorchVision BSD-3-Clause + ImageNet terms |
| `partial/mbv2_coco_partial.pth` | MobileNetV2 COCO partial backbone weights (`P4`) | OpenMMLab Apache-2.0 |

> [!IMPORTANT]
> CPU unit/smoke tests synthesize temporary 7-class KITTI starts in ephemeral directories to verify model graph wiring and parameter hashes. Synthetic test checkpoints are never written to `assets/` and must never substitute for the release `trained7.pt` starts.

## Re-importing External V3 KITTI Starts

If you exported an independent upstream KITTI V3 `work/` tree and need to populate `starts/{effv2,mbv2}/starts/{trained7.pt,manifest.json}` directly from it:

```bash
python scripts/import_kitti_starts.py /path/to/exported-work
python scripts/import_kitti_starts.py /path/to/exported-work --apply
python -m fppi check --suite KITTI_PAPER --assets-only
```

`import_kitti_starts.py` verifies teacher SHA-256, backbone state digest, and file SHA-256 before copying absent files cleanly without rebuilding [`lock_manifest.json`](../configs/protocols/lock_manifest.json).
