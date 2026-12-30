# Experiment Matrix and Protocol Migration

## Planned Execution Suites

| Suite | Scope | Stage Jobs |
|---|---|---:|
| `KITTI_PAPER` | 9 formal KITTI conditions across 2 backbones x 3 seeds | 30 S1, 54 S2 |
| `KITTI_DEFAULT` | `C_default` slice from `KITTI_PAPER` | 6 S1, 6 S2 (included above) |
| `KITTI_PROBE` | Zero-update `C_default` sanity probe (1 per backbone) | 2 |
| `KITTI_MATCHED` | Legacy matched-BN random frozen control (`random7_matched_bn`) | 12 |
| `P0`, `P1` | COCO EfficientNetV2-S and MobileNetV2 `A` / `B` / `C` (seeds 1–3) | 15 each |
| `P2` | COCO shared `DE` pre-alignment + `D` and `E` supervised stages | 18 |
| `P3` | KITTI EfficientNetV2-S ImageNet partial initialization `A` / `B` | 9 |
| `P4` | KITTI MobileNetV2 ImageNet & COCO partial initialization `A` / `B` | 18 |
| `COCO_DEFAULT` | COCO `C_default` (`effv2`, `mbv2`, seeds 1–3) | 12 |
| `teacher` | Fixed COCO YOLOv8n teacher validation | 1 |

Across all suites there are **186 unique planned job nodes**, preserving the 75-row schedule table in [`configs/jobs/p0_p4.csv`](../configs/jobs/p0_p4.csv). Use `fppi plan --suite <SUITE> --dependencies --list` to inspect concrete prerequisites. Note that `COCO_DEFAULT` provides a 3-seed expansion; pass `--seed 1` explicitly when matching the Seed-1 COCO benchmark.

## Nine Paper Conditions

| Manuscript Arm | KITTI `arm` | COCO `arm` | Stage 1 (Pre-Alignment) | Stage 2 Entry & Supervision |
|---|---|---|---|---|
| Warm-start | `warm7_keep` | `A` | Skipped | Untouched teacher/paired path, GT |
| FPPI | `frozen7_keep` | `B` | Freeze trained path, align backbone | Keep frozen path, GT |
| Joint / restore | `joint7_common_keep` | `D` | Joint update (shared S1 checkpoint) | Restore original teacher path, GT |
| Joint / retain | `joint7_update` | `E` | Joint update (shared S1 checkpoint) | Retain updated S1 path, GT |
| Random frozen / restore | `C_default` (`random7_default_bn`) | `C_default` | Fixed default random params & BN stats | Restore original teacher path, GT |
| GT+KD init. | `gt_kd7` | — | Supervised GT + output matching | Retain path, GT |
| GT-only init. | `gt_gt7` | — | Supervised GT pre-alignment | Retain path, GT |
| Direct KD | `direct` | — | Skipped | Online direct feature distillation, GT+KD |
| Cross-head KD | `cross` | — | Skipped | Online cross-head distillation, GT+KD |

Historical matched-BN random frozen controls (`random7_matched_bn` on KITTI and `C` on COCO) are kept as separate arms for controlled comparison rather than overwriting `C_default`. Comparing `B` vs. `C_default` evaluates full prediction-path reuse (weights + BN statistics), while comparing `C` vs. `C_default` isolates BN running statistics given identical random path weights.

## Protocol & Implementation Details

- **Provenance and Identity**: [`configs/protocols/origin.json`](../configs/protocols/origin.json) pins upstream source digests. Each run records a `protocol_id` (experimental protocol and input identity), `implementation_id` (source and config tree digest), their combined `generation`, and a per-launch `run_id` containing host/device telemetry.
- **COCO Trainer (`src/fppi/coco/`)**: Replicates the custom Epoch-1..50 loop, per-epoch seed progression (`seed + 1000003 * ep`), official `pycocotools` COCOeval evaluation (including Epoch 0 baseline), teacher Layer `10 ->` student Layer `8` prediction-path interface mapping, `ModelEMA`, and locked 80-class initial weights (`assets/starts/coco/*_random80.pt`).
- **KITTI Trainer (`src/fppi/kitti/`)**: Consolidates V3 controls, online distillation (`direct` / `cross`), and supervised-init protocols under [`src/fppi/kitti/`](../src/fppi/kitti/) and [`configs/protocols/kitti_v3.json`](../configs/protocols/kitti_v3.json) with Ultralytics `InfiniteDataLoader` (8 workers), auditing the first 3 batches of S1 and S2 against [`configs/protocols/kitti_streams.json`](../configs/protocols/kitti_streams.json).
- **Bundled Ultralytics Fork (`third_party/ultralytics_fppi/`)**: Self-contained Ultralytics `8.3.229` fork carrying custom EfficientNetV2-S (`effv2-yolo.yaml`) and MobileNetV2 (`mbv2-yolo.yaml`) YAML/module blocks without `sys.path` hacks or external directory mounts.
