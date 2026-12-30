# FPPI: Frozen Prediction-Path Initialization for Early Adaptation of Heterogeneous Object Detectors

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Official codebase and archival reproduction suite for **Frozen Prediction-Path Initialization (FPPI)**, covering the 7-class KITTI main cohort, COCO 2017 cross-dataset ablation (`A`, `B`, `C`, `C_default`, `D`, `E`), partial backbone pretraining injections (`P3`, `P4`), and exact verification of the tables and figures reported in the manuscript.

---

## Capabilities Overview

| Workflow | Requirements | Entry Point |
|---|---|---|
| **Offline paper reproduction (KITTI + COCO)** | Python standard library (`+ numpy/matplotlib/fonttools` for figures) | `python -m fppi reproduce --figures` |
| **Release asset verification & download** | GitHub Release [`v1.0.0`](https://github.com/NikelChieh/FPPI/releases/tag/v1.0.0) bundle or local archive | `python scripts/fetch_assets.py` |
| **CPU preflight, DAG inspection & smoke tests** | Python 3.10+, CPU PyTorch + torchvision + pytest | `python -m fppi doctor` / `pytest` |
| **Full GPU training & evaluation** | Linux x86\_64, CUDA GPU (`>= 24 GiB` VRAM recommended), COCO 2017 / KITTI datasets | `python -m fppi run --suite ... --gpu 0` |

> [!NOTE]
> The git repository ships source code, experiment protocols, and sanitized benchmark logs only. Model checkpoints (11 verified `.pt`/`.pth` files plus 2 start manifests; `269.58 MiB` compressed, `299.10 MiB` unpacked) are distributed separately via the GitHub Release `v1.0.0` asset bundle `fppi-v1.0.0-assets.tar.gz` due to Git file limits and mixed upstream dataset/model licensing terms.

---

## Quickstart

### 1. Install (Code & Offline Reproduction)

```bash
git clone https://github.com/NikelChieh/FPPI.git
cd FPPI

python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\activate
python -m pip install torch torchvision
python -m pip install -r configs/env/requirements_transfer.txt
python -m pip install -e . --no-deps --no-build-isolation
```

Verify the offline reproduction suite immediately without downloading checkpoints or datasets:

```bash
python -m fppi plan --suite KITTI_PAPER
python -m fppi reproduce --figures --out outputs/paper-check
```

This checks all 54 KITTI supervised CSV logs (2,700 epochs) and 15 sanitized COCO Seed-1 JSON logs against the exact baselines reported in the manuscript for **Tables 3, 4, 5, S2**, paired contrasts **S1–S3**, and renders **Figures 6–9** in PNG, PDF, and SVG formats.

### 2. Fetch and Verify Model Assets (Optional / Required for Training)

Download and checksum-verify the release asset bundle into `assets/`:

```bash
python scripts/fetch_assets.py --download
python -m fppi check --suite ALL --assets-only
```

If you already downloaded `fppi-v1.0.0-assets.tar.gz` manually:

```bash
python scripts/fetch_assets.py --unpack /path/to/fppi-v1.0.0-assets.tar.gz
```

Every checkpoint is verified against the SHA-256 digests pinned in [`configs/protocols/weights.json`](configs/protocols/weights.json). See [`assets/README.md`](assets/README.md) for per-file provenance and license terms.

### 3. Linux GPU Setup & Training

The reference GPU training stack targets Linux x86\_64, Python 3.10, PyTorch 2.10.0 (`cu128`), torchvision 0.25.0, NumPy 2.2.6, `pycocotools==2.0.10`, and the bundled customized Ultralytics 8.3.229 fork under [`third_party/ultralytics_fppi`](third_party/ultralytics_fppi).

```bash
bash scripts/bootstrap_env.sh
source .venv/bin/activate
cp configs/machine.example.yaml configs/machine.yaml   # edit dataset/run paths

python -m fppi doctor
python -m fppi run --suite KITTI_DEFAULT --arch mbv2 --seed 1 --gpu 0 --dry-run
python -m fppi run --suite COCO_DEFAULT --arch effv2 --seed 1 --gpu 0 --dry-run
```

For dataset preparation, multi-GPU scheduling, checkpoint recovery, and daemon execution, read [`docs/deployment.md`](docs/deployment.md).

---

## Documentation Index

- [`docs/experiments.md`](docs/experiments.md) — Suite inventory (186 planned nodes), 9 paper conditions, and COCO/KITTI protocol definitions
- [`docs/reproduction.md`](docs/reproduction.md) — Archival KITTI and COCO reproduction pipeline, metrics (`AULC@1:10`, `E2A`, `TTA`), and `summarize` rules
- [`docs/deployment.md`](docs/deployment.md) — Linux GPU installation, dataset preparation, single-GPU reservation, and recovery
- [`docs/verification.md`](docs/verification.md) — Clean-environment verification scope, test coverage, and observed results
- [`assets/README.md`](assets/README.md) — Release checkpoint bundle contents, SHA-256 ledger, and non-commercial / upstream terms
- [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) — Detailed license and dataset-attribution audit for code, packages, and weights

---

## Licensing and Citation

- **Source code and customized Ultralytics fork**: Licensed under GNU AGPL-3.0 ([`LICENSE`](LICENSE)).
- **Model weights**: Derived YOLOv8n/student weights carry GNU AGPL-3.0; KITTI checkpoints were trained on KITTI Object Detection data and are additionally restricted to **non-commercial research use** (`CC BY-NC-SA 3.0`); TorchVision (`BSD-3-Clause` / ImageNet terms) and OpenMMLab (`Apache-2.0`) partial weights preserve their upstream licenses. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

If you use this codebase or benchmark artifacts in your research, please cite via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{ni2026fppi,
  author  = {Ni, Kaijie and Liu, Jingxian and Ding, Siran and Deng, Junyi},
  title   = {FPPI: Frozen Prediction-Path Initialization for Early Adaptation of Heterogeneous Object Detectors},
  version = {1.0.0},
  url     = {https://github.com/NikelChieh/FPPI}
}
```
