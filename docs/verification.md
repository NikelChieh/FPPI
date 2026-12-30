# Verification Record

This document records verified checks on clean isolated environments alongside what requires full Linux CUDA hardware and raw datasets.

## Verified Scope (`v1.0.0`)

Verified from a fresh `git clone` of the release repository on **Linux `x86_64` (`Python 3.10.22`)** with `torch==2.10.0+cpu`, `torchvision==0.25.0+cpu`, `numpy==2.2.6`, `pycocotools==2.0.10`, and the bundled customized Ultralytics `8.3.229`:

| Check | Result | Scope & Evidence |
|---|---|---|
| Dependency consistency | **Passed** | `uv pip check` / `pip check`: `50` installed packages compatible, `0` broken |
| Shell script syntax | **Passed** | `bash -n scripts/bootstrap_env.sh scripts/launch_daemon.sh` exited `0` |
| Lock & code integrity | **Passed** | `fppi.core.preflight.verify_lock()` returned `[]` (SHA-256 parity across `code_manifest` and `protocol_manifest`) |
| Offline paper reproduction | **Passed** | Verified `54` KITTI runs (`2,700` supervised epochs) and `15` sanitized COCO Seed-1 JSON logs; exact table match (`table3.csv`, `table4.csv`, `table5.csv`, `tableS2.csv`), paired tables (`S1`–`S3`), summaries (`coco_summary.csv`, `coco_comparisons.csv`), curve CSVs, and rendered `Figure_6`–`Figure_9` (`.png`, `.pdf`, `.svg`) |
| Mode A (code-only clone, no weights) | **36 passed, 7 skipped** | `fppi doctor` (`nms: passed`), `fppi plan --suite KITTI_PAPER` (`84` jobs), expected exit `2` on `check --assets-only` without bundle; skipped tests were the `5` teacher-requiring COCO pipeline tests and `2` opt-in `FPPI_KITTI_SMOKE=1` tests; Linux POSIX `flock` lock contention test and canonical KITTI split verification (`5,984` train / `1,497` val) passed |
| Release asset bundle verification | **Passed (`13/13`)** | Verified `fppi-v1.0.0-assets.tar.gz.sha256` (`269.58 MiB` compressed), unpacked with `scripts/fetch_assets.py --unpack`, passed `fppi check --suite ALL --assets-only` across all `11` `.pt`/`.pth` checkpoints (`weights.json`) and `2` KITTI start manifests (`errors: []`) |
| Mode B (full CPU synthetic suite) | **43 passed, 0 skipped** | `FPPI_KITTI_SMOKE=1 pytest -v tests`: COCO `A`/`B`/`C`/`C_default`/`D`/`E`, state fingerprint & BN-only checks, epoch recovery `[B-S1]` & `[A-S2]`, POSIX `flock` contention, canonical KITTI split (`5,984`/`1,497`), and synthetic KITTI S1/S2/joint/probe/distillation handoffs |

## Environment Notes & Limitations

1. **Full 30+50 epoch GPU training**: Offline reproduction and CPU synthetic smoke tests verify reproducibility of the logs reported in the manuscript and correctness of the training/recovery wiring, but do not replace full Linux `x86_64` CUDA training (`PyTorch 2.10.0+cu128`) on complete COCO 2017 (`118,287` train / `5,000` val images) and 7-class KITTI (`5,984` train / `1,497` val images) datasets.
2. **Windows vs. Linux file locking**: `tests/test_hardware.py::TestGpuGuard::test_two_real_contenders_and_reacquisition` exercises real POSIX `flock` contention; it passes on Linux and skips cleanly on Windows (`requires Linux flock`).
3. **Resumption semantics**: COCO resumes mid-run from the latest committed epoch checkpoint (`model`, `ema`, `optimizer`, `scheduler`, pending grad accumulation); KITTI reuses committed stage artifacts and restarts incomplete stages cleanly from their entry checkpoint.

## Re-running Verification Locally

```bash
export FPPI_KITTI_SMOKE=1
export CUDA_VISIBLE_DEVICES=""
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export YOLO_CONFIG_DIR="$PWD/outputs/test-yolo"
export MPLCONFIGDIR="$PWD/outputs/test-mpl"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

python -m pytest -v -p no:cacheprovider --tb=short tests
python -m fppi reproduce --out outputs/paper-check --figures --dpi 180
```

> [!TIP]
> Start a fresh shell before launching GPU training so `CUDA_VISIBLE_DEVICES=""` from CPU verification is not inherited.
