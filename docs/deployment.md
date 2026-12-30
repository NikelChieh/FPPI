# Deployment, Dataset Preparation, and Recovery

## 1. Environment Installation

This repository is self-contained and installed in editable mode. The reference training stack targets:

- **OS / Arch**: Linux `x86_64`
- **Python**: `3.10`
- **Core stack**: PyTorch `2.10.0` + CUDA `12.8`, `torchvision 0.25.0`, NumPy `2.2.6`, `pycocotools 2.0.10`, and the bundled Ultralytics `8.3.229` fork under [`third_party/ultralytics_fppi`](../third_party/ultralytics_fppi).

Host drivers must match CUDA 12.8. Do **not** install upstream PyPI `ultralytics` into the same environment or append the repository root manually to global `PYTHONPATH`.

```bash
cd FPPI
bash scripts/bootstrap_env.sh
source .venv/bin/activate
python scripts/fetch_assets.py --download
python -m fppi doctor
python -m fppi plan
```

`scripts/bootstrap_env.sh` selects `PYTHON_BIN` (default `python3.10`), creates `FPPI_VENV` (default `.venv`), installs `torch`/`torchvision` (`cu128`), `configs/env/requirements_transfer.txt` (including `pycocotools==2.0.10`), and edits-installs `.`. `fppi doctor` validates CPU NMS execution, `ModelEMA`, `pycocotools` COCOeval bindings, and the customized `ultralytics` import location. Every GPU subprocess re-verifies NMS on its bound card before starting training.

## 2. Host Configuration and Datasets

Copy [`configs/machine.example.yaml`](../configs/machine.example.yaml) to `configs/machine.yaml` (gitignored). Relative paths in `configs/machine.yaml` resolve from the repository root. You can also override directories via environment variables:

```bash
export FPPI_COCO_ROOT=/data/coco
export FPPI_KITTI_ROOT=/data/kitti
export FPPI_RUNS_DIR=/data/fppi_runs
```

Keep datasets and training outputs in separate directories; use a clean output root on new hosts.

### Single-GPU Admission Guard

- `gpu: auto` selects an idle physical GPU without active compute processes; specifying a physical index or full `GPU-...` UUID pins execution to that single device.
- Multi-GPU DDP (`CUDA_VISIBLE_DEVICES=0,1`, `WORLD_SIZE`, `RANK`, `LOCAL_RANK`) is rejected; if `CUDA_VISIBLE_DEVICES` is set externally, it must match the single selected device.
- Default resource thresholds in `configs/machine.example.yaml` are `23800 MiB` free VRAM, `8 GiB` free host RAM, and `6 GiB` free disk space (a launch guard, not a full-campaign disk budget estimate). Training preserves completed checkpoints, EMAs, optimizer states, and attempt logs without auto-pruning.

### COCO 2017

An extracted COCO directory must contain `train2017/`, `val2017/`, and `annotations/instances_{train2017,val2017}.json`. Alternatively, unpack standard COCO archives (`train2017.zip`, `val2017.zip`, `annotations_trainval2017.zip`) with CRC conflict verification:

```bash
# Existing extracted directory
fppi prepare --dataset COCO
# Or unpack from local zip archives
fppi prepare --dataset COCO --source /path/to/coco-archives

fppi check --suite COCO_DEFAULT --assets-only
fppi check --suite COCO_DEFAULT
```

Formal COCO checks require `118,287` training images, `5,000` validation images, and exact SHA-256 verification of both annotation JSON files. Training reads COCO annotations directly via `COCOData`. If you supply an audited `coco_pairing` directory in `coco_references`, all epochs of that seed's S1/S2 input stream signatures are checked against it; otherwise new pairing records are written into the active run root. Never pool wall-clock timings collected across different GPU hardware.

### KITTI Object Detection (7 Classes)

First unpack or import the release assets (ensuring `trained7.pt`, `random_matched7.pt`, `kitti_teacher7.pt`, and `manifest.json` exist under `assets/`). Pre-converted 7-class YOLO datasets go under `images/{train,val}` and `labels/{train,val}`. When converting from raw KITTI `training/{image_2,label_2}`, the repository bundles the exact 5,984-image `train.txt` and 1,497-image `val.txt` ID lists under [`configs/datasets/splits/`](../configs/datasets/splits/) so `fppi prepare --dataset KITTI --source /data/raw-kitti` uses the manuscript splits by default (override with `--splits /path/to/splits` if needed):

```bash
# Existing 7-class YOLO directory
fppi prepare --dataset KITTI
# Or raw KITTI object/training data (uses bundled configs/datasets/splits by default)
fppi prepare --dataset KITTI --source /data/raw-kitti
# Optional custom splits override
fppi prepare --dataset KITTI --source /data/raw-kitti --splits /path/to/splits

fppi check --suite KITTI_PAPER --assets-only
fppi check --suite KITTI_PAPER
```

`prepare` retains the seven target classes (`Car`, `Van`, `Truck`, `Pedestrian`, `Person_sitting`, `Cyclist`, `Tram`), clips normalized boxes to image bounds, generates an isolated `fppi_kitti.yaml`, and builds clean label caches without altering original YAML files. Data checks require `5,984` training and `1,497` validation images and verify per-class instance counts, duplicate IDs, and formal historical batch fingerprints.

## 3. Running Training and Calibration

```bash
# Preview dependency DAG and planned jobs (no GPU opened)
fppi run --suite KITTI_DEFAULT --arch effv2 --seed 1 --gpu 0 --dry-run
fppi run --suite COCO_DEFAULT --arch effv2 --seed 1 --gpu 1 --dry-run
fppi plan --suite KITTI_PAPER --arm joint7_common_keep --seed 1 --dependencies --list

# GPU-allocating commands (choose one)
fppi calibrate --arch effv2 --gpu 0
fppi run --suite COCO_DEFAULT --arch effv2 --seed 1 --gpu 0
fppi run --suite KITTI_PAPER --arch mbv2 --seed 1 --gpu 0
fppi run --job EfficientNetV2_s1_D_S2 --gpu 0
```

- `fppi calibrate` runs one real `640x640`, batch-16 COCO step across `B`, `C`, `C_default`, `DE`, and S2 to measure peak memory allocation without writing formal job results.
- `fppi run` requires an explicit `--suite` or `--job` (`--suite ALL` is refused on `run` to prevent unintended full-cohort scheduling).
- COCO training automatically ensures a committed teacher evaluation exists first; `KITTI_DEFAULT` runs its zero-update probe prior to training `C_default`. File/device locks serialize concurrent launches and reject duplicate active workers on the same card.

## 4. Monitoring, Recovery, and Summarization

```bash
# Optional background single-GPU queue launcher (Linux)
bash scripts/launch_daemon.sh --suite P0 --seed 1 --gpu 0
fppi status --suite P0
fppi summarize --out outputs/new-training
```

- **COCO recovery**: End-of-epoch checkpoints save model, EMA, optimizer, scheduler, unapplied gradient accumulation state, and epoch history. Re-running the same `--job` / `--suite` against the same `work` directory resumes from the latest committed epoch; resumed wall-clock segments flag any incomplete timing intervals (`timing_gaps`).
- **KITTI recovery**: Stage boundaries with committed `done.json` are verified and reused; incomplete stages restart cleanly from their stage entry checkpoint while archiving earlier `attempts/` directories to preserve deterministic worker RNG progression.
- **Maintainer lock**: Source and protocol changes are hashed in [`configs/protocols/lock_manifest.json`](../configs/protocols/lock_manifest.json). After auditing controlled edits, maintainers update the lock explicitly with `python scripts/build_lock.py --reviewed`.
