# Third-Party Licenses, Asset Provenance, and Distribution Terms

The combined `FPPI` codebase bundles and imports a modified derivative of
Ultralytics YOLO (`third_party/ultralytics_fppi`) inside the same Python
distribution (`pyproject.toml`). Consequently, the repository source code as a
whole is distributed under the **GNU Affero General Public License v3.0
(AGPL-3.0)** (see [`LICENSE`](LICENSE)).

Original research orchestration, reporting, and protocol-verification modules
authored for this study under `src/fppi/`, `scripts/`, `configs/`, `tests/`,
and `reproduction/` are compatible with AGPL-3.0 and carry the upstream
conditions documented below.

---

## 1. Vendored Software Components

| Component | Path | Upstream License | Notes |
|---|---|---|---|
| Modified Ultralytics YOLO (v8.3.229 derivative) | `third_party/ultralytics_fppi/` | **GNU AGPL-3.0** | Upstream [`LICENSE`](third_party/ultralytics_fppi/LICENSE) and [`CITATION.cff`](third_party/ultralytics_fppi/CITATION.cff) preserved. Custom modules added: `mobilenetv2.py`, `efficientnetv2.py`, custom model YAMLs, and transfer utilities. |

---

## 2. Model Checkpoints & Start States (`fppi-v1.0.0-assets.tar.gz`)

Model weights and start states (11 `.pt`/`.pth` files plus 2 KITTI start manifests;
`269.58 MiB` compressed, `299.10 MiB` unpacked) are distributed
separately from the Git repository via the **GitHub Release `v1.0.0` asset
bundle** (`fppi-v1.0.0-assets.tar.gz`) and verified by SHA-256 against
[`configs/protocols/weights.json`](configs/protocols/weights.json).

**Important non-commercial restriction:** Several model checkpoints are derived
from the KITTI 2D Object Detection benchmark (**CC BY-NC-SA 3.0**) or ImageNet
pretrained weights (non-commercial research/educational terms). Commercial use of
those derived checkpoints is **not** permitted without separate authorization
from the upstream dataset/weight copyright holders.

| File in `assets/` | Role | Upstream / Training Source | Governing License / Terms |
|---|---|---|---|
| `teachers/yolov8n.pt` | Fixed COCO 80-class teacher | Ultralytics official `yolov8n.pt` (MS COCO) | **GNU AGPL-3.0** (Ultralytics); COCO dataset terms |
| `starts/coco/effv2_random80.pt`<br>`starts/coco/mbv2_random80.pt` | Fixed 80-class COCO student initial states | Built with `third_party/ultralytics_fppi` (`seed 1729`) | **GNU AGPL-3.0** |
| `teachers/kitti_teacher7.pt` | Fixed 7-class KITTI teacher | Trained on KITTI 2D Object Detection using Ultralytics YOLOv8 | **GNU AGPL-3.0** + **CC BY-NC-SA 3.0** (KITTI, **Non-Commercial ShareAlike**) |
| `starts/{effv2,mbv2}/starts/trained7.pt`<br>`starts/{effv2,mbv2}/starts/random_matched7.pt` | KITTI 7-class student starting checkpoints & BN states | Derived from KITTI teacher path + student init | **GNU AGPL-3.0** + **CC BY-NC-SA 3.0** (**Non-Commercial ShareAlike**) |
| `partial/effv2_imagenet_partial.pth`<br>`partial/mbv2_imagenet_partial.pth` | Sparse ImageNet-1K backbone overlays (P3–P4 transfer) | Parameter subsets extracted from `torchvision.models` (`efficientnet_v2_s-dd5fe13b.pth`, `mobilenet_v2-7ebf99e0.pth`) | **BSD-3-Clause** (TorchVision code/release); **ImageNet-1K** non-commercial research/educational terms |
| `partial/mbv2_coco_partial.pth` | Sparse COCO detection backbone overlay (P4 transfer) | Parameter subset extracted from OpenMMLab MMDetection (`ssdlite_mobilenetv2_scratch_600e_coco`) | **Apache-2.0** (OpenMMLab / MMDetection); MS COCO dataset terms |

Users who do not wish to download redistributed KITTI/pretrained binaries can
inspect source checksums and rebuild official partial overlays directly from the
upstream TorchVision / OpenMMLab URLs recorded in the documentation.

---

## 3. External Datasets (Not Redistributed)

This repository does **not** redistribute any raw dataset images or annotations.
Users must obtain datasets directly from their official distributors and comply
with their terms:

- **KITTI 2D Object Detection** (Geiger et al., CVPR 2012):
  Licensed under **CC BY-NC-SA 3.0** (Creative Commons
  Attribution-NonCommercial-ShareAlike 3.0 Unported). Non-commercial academic
  and research use only.
- **MS COCO 2017** (Lin et al., ECCV 2014):
  COCO annotations are licensed under **CC BY 4.0**. Images remain subject to
  original Flickr user licenses and the COCO Terms of Use.
- **ImageNet-1K** (Russakovsky et al., IJCV 2015):
  Subject to ImageNet non-commercial research and educational terms of access.

---

## 4. Runtime Python Dependencies

Python packages pinned in [`configs/env/requirements_transfer.txt`](configs/env/requirements_transfer.txt)
are installed from PyPI / PyTorch wheels (the Linux `pycocotools` wheel binary is
not bundled in Git):

- `torch`, `torchvision`: **BSD-3-Clause**
- `pycocotools` (`2.0.10`): **BSD-2-Clause** (MS COCO API license)
- `numpy`, `scipy`, `pandas`, `Pillow`, `pytest`, `PyYAML`, `packaging`, `einops`, `polars`, `seaborn`, `requests`, `psutil`, `tqdm`: Permissive (**BSD-3-Clause**, **MIT**, **Apache-2.0**, or **HPND**)
- `matplotlib`: **PSF-based Matplotlib license**
- `ultralytics-thop`: **GNU AGPL-3.0**
