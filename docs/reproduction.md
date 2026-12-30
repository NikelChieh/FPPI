# Paper Reproduction and Run Summarization

## Reproducing KITTI and COCO Results Reported in the Manuscript

From the repository root, run either the CSV/table verification only (Python stdlib) or full reproduction including vector and raster figures (adds `numpy`, `matplotlib`, `fonttools`):

```bash
# Exact table/summary/comparison CSV verification (both KITTI + COCO)
python -m fppi reproduce --out outputs/paper

# Also render Figures 6, 7, 8 (KITTI) and Figure 9 (COCO) as PNG, PDF, and SVG
python -m fppi reproduce --out outputs/paper --figures --dpi 180

# Restrict to one benchmark when desired
python -m fppi reproduce --out outputs/paper_kitti --dataset kitti --figures
python -m fppi reproduce --out outputs/paper_coco --dataset coco --figures
```

- **No network access, datasets, model weights, or GPUs are required.**
- Specify `--dpi 1000` for camera-ready high-resolution PNGs; `.pdf` and `.svg` outputs are vector graphics with embedded fonts.
- Plot fonts prioritize Arial / Cambria Math when installed locally and fall back cleanly to Liberation Sans / DejaVu Sans and STIX glyphs across Linux/Windows environments.

### KITTI Archive Scope (`reproduction/reference/`)

Backed by the `KITTI 2026-12-24 v2` snapshot under [`reproduction/reference/`](../reproduction/reference/): verifies SHA-256 checksums of all 54 supervised run CSVs (`2,700` epoch rows) and checks epoch continuity, `[0, 1]` metric bounds, and monotonic wall-clock logs.

| Generated Output | Contents |
|---|---|
| `table3.csv` | Five prediction-path ablations x 2 backbones, paired `AULC@1:10` differences vs. warm-start |
| `table4.csv` | Nine formal KITTI conditions x 2 backbones (18 rows) |
| `tableS2.csv` | Stage durations, hit seed counts, and online / total time-to-accuracy (minutes) |
| `paper_seeds.csv` | All 54 individual seed metrics (pre-supervision AP left empty on KITTI) |
| `S1_paired_aulc.csv`, `S2_paired_aulc.csv`, `S3_paired_aulc.csv` | Paired per-seed differences, mean, and sample SD (`S2_paired_aulc.csv` is the S2 pairing analysis, distinct from timing `tableS2.csv`) |
| `figure6_*.csv`, `figure7_*.csv`, `figure8_*.csv` | 7 curve/inset/bar-plot data tables |
| `Figure_6`, `Figure_7`, `Figure_8` (`.png/.pdf/.svg`) | Multi-panel KITTI comparison, bar/scatter, and timing figures |

All 46 formatted LaTeX table rows (`table3.csv`, `table4.csv`, `tableS2.csv`) are matched string-for-string against golden baselines, and all numeric tables are checked within `1e-12` absolute tolerance. Key verified archival metrics include MobileNetV2 FPPI Epoch-1 AP50 = `0.5148` and cached online TTA reductions of `37.4%` (EfficientNetV2-S) and `26.8%` (MobileNetV2).

### COCO 2017 Seed-1 Archive Scope (`reproduction/coco/`)

Backed by 15 sanitized Seed-1 JSON logs (`COCO_teacher.json` + `A`, `B`, `C_default`, and `C` across `effv2` and `mbv2`) under [`reproduction/coco/`](../reproduction/coco/): verifies manifest/file SHA-256 digests, teacher threshold `0.75 * AP`, stage optimizer step counts (`221,790` S1 steps / `97,649` S2 steps), epoch continuity (`0..50` for S2), and cross-backbone frozen teacher prediction-path identity on `B`.

| Generated Output | Contents |
|---|---|
| `table5.csv` | Manuscript Table 5 rows (`effv2` and `mbv2` across `A`, `B`, `C_default`) |
| `coco_summary.csv` | Full 8-row Seed-1 metrics across all 4 COCO arms (`A`, `B`, `C_default`, `C`) |
| `coco_comparisons.csv` | 12 pairwise comparisons (`B-A`, `B-C_default`, `C_default-A`, `C_default-C`, `B-C`, `C-A` per backbone) |
| `figure9_curve_values.csv` | Epoch `0..50` AP and delta-vs-warm-start values |
| `Figure_9` (`.png/.pdf/.svg`) | COCO Epoch 1–50 mAP50–95 trajectories, Epoch 1–10 zoom insets, and Epoch-0 points |

## Metric Definitions

- **Accuracy scale**: Normalized `[0, 1]` scale where `AP` denotes `mAP@[.50:.95]` and `AP50` denotes `mAP@0.50`.
- **Early learning (`AULC@1:10`)**: Trapezoidal integral of `AP` across supervised epochs `1..10` normalized by `9`: \(\frac{1}{9}\sum_{e=1}^{9}\frac{\text{AP}_e + \text{AP}_{e+1}}{2}\).
- **Epochs-to-Accuracy (`E2A`) & Time-to-Accuracy (`TTA`)**: On KITTI, `E2A` is the first epoch where the 3-seed mean AP curve reaches `0.50`, and `TTA` averages each seed's hitting time (reported only when all 3 seeds hit). On COCO, threshold \(\tau = 0.75 \times \text{AP}_{\text{teacher}}\) is evaluated unrounded on `A`, `B`, `C_default`, `C`; hits on Epoch 0 are annotated with `*` (e.g., `1*` on Table 5 for arm `B`).

## Summarizing New Training Runs

```bash
python -m fppi summarize --work /path/to/runs --out outputs/current
```

`summarize` collects committed `done.json` records (rejecting smoke-test runs and incompatible dataset `generation` IDs), outputs `coverage.csv`, `curves.csv`, `seeds.csv`, complete-trio `groups.csv` / `paired.csv`, and automatically compiles `kitti_paper/` tables if all 54 KITTI runs complete with intact timing metadata.
