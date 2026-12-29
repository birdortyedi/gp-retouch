# GP-Retouch

> **Closed-Form Retouching Transfer by Meta-Learning Gaussian-Process Color Transforms**  
> Furkan Kınlı and Barış Özcan. *Under review*, 2026.

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) [![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)

![One reference pair, the solved color transform, and four new images](assets/teaser.png)

GP-Retouch learns a retouching edit from **one before/after photo pair** and applies it to new photos. It fits the edit with **a single exact linear solve** on meta-learned pixel features, so it needs no gradient steps at test time.

- **More accurate:** the best result on all five metrics of the retouching transfer benchmark (RTD, 1,342 tasks).
- **Fast and light:** 0.27 s and 0.87 GB per task on an RTX 2080 Ti, 54 times faster than 100 steps of test-time optimization with [MetaDC-INR](https://github.com/birdortyedi/MetaDC-INR-retouching-transfer).
- **Deterministic:** the same reference pair and seed give the same edit for a given software version.
- **Controllable:** edit strength and the blend of two edits can be changed exactly, without fitting again.

![Results on RTD: reference pair, input, 3D LUT, INRetouch, MetaDC-INR, GP-Retouch and ground truth](assets/results_rtd.jpg)

*Selected tasks from the RTD test set. The number on each result is its CIEDE2000 error (lower is better).*

**Contents:** [Method](#method) · [Repository structure](#repository-structure) · [Setup](#setup) · [Transfer an edit](#1-transfer-an-edit) · [Python API](#2-python-api) · [Training](#3-training) · [Evaluation](#4-evaluation) · [Results](#results) · [Limitations](#limitations) · [Citation](#citation)

---

## Method

![Overview: the matrix of the solve depends only on the reference input, and each edit needs one solve](assets/method.png)

Each pixel color is corrected by a model that is linear in the fitted weights `W`, in the Oklab color space:

```
y_p = x_p + f_p^T W          W_hat = (G + P)^-1 (B + P W_0)
```

| Part | Weights | Role |
|:---|:---:|:---|
| **Global** | 516 × 3 | A 3 × 4 affine color transform for each pixel, linear in the network features. It handles edits that vary over the image, such as vignettes. |
| **Local** | up to 256 × 3 | A Gaussian-process correction anchored at colors of the reference photo. It handles edits of single colors. |

`G` and `B` are averages over the pixels of the reference pair. The prior mean `W_0`, the prior precision `P`, the kernel and the feature network (0.49M parameters in total) are meta-learned by backpropagating through the solve.

---

## Repository structure

```
gp-retouch/
├── gp_retouch/
│   ├── model.py        # network, anchors, closed-form solve and rendering
│   ├── color.py        # sRGB <-> Oklab
│   ├── metrics.py      # PSNR, SSIM, LPIPS, CIEDE2000 and CIE76
│   └── utils.py        # image loading and the RTD and IFFI task lists
├── transfer.py         # apply the edit of one pair to your own photos
├── train.py            # meta-training with the exact gradient through the solve
├── evaluate.py         # RTD and IFFI benchmarks
├── check.py            # self-check on synthetic images, no dataset needed
├── data/iffi_pairs.csv # target and reference photos of the IFFI benchmark
└── assets/             # figures of this page
```

---

## Setup

### Installation

```bash
git clone https://github.com/birdortyedi/gp-retouch.git
cd gp-retouch
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.7.1, kornia 0.7.3, lpips 0.1.4 and scikit-image 0.24.0 on an NVIDIA RTX 2080 Ti (11 GB). Transfer and evaluation also run on the CPU.

### Weights

Trained GP-Retouch weights are not included in this repository. Training starts from the public MetaDC-INR weights:

```bash
mkdir -p weights
curl -L -o weights/metadc_inr.pth https://github.com/birdortyedi/MetaDC-INR-retouching-transfer/raw/master/weights/meta_model_ft.pth
```

[Training](#3-training) writes `weights/gp_retouch.pth`, which the other scripts load by default.

### Self-check

```bash
python check.py
```

This tests the fit and the training gradient on synthetic images in a few seconds on the CPU. It needs only `weights/metadc_inr.pth`.

### Datasets

The datasets are not included and have their own terms.

- **RTD**, the retouching transfer dataset, for training and evaluation: see the [INRetouch project page](https://omaralezaby.github.io/inretouch/).
- **IFFI**, photos with 16 Instagram filters, for evaluation only: see [instagram-filter-removal-pytorch](https://github.com/birdortyedi/instagram-filter-removal-pytorch).

Expected folders:

```
Retouch_Transfer_Dataset/
├── Train/
│   ├── natural/                 # input photos
│   └── Presets/<preset>/        # the same photos after each preset
└── Benchmark/
    ├── references_file.txt      # target and reference photo of each task
    ├── Test/
    │   ├── natural/
    │   └── Presets/<preset>/
    └── Test_References/
        ├── natural/
        └── Presets/<preset>/

IFFI-dataset-raw/test/
├── Original/
└── <filter>/                    # one folder for each of the 16 filters
```

---

## 1. Transfer an edit

```bash
python transfer.py --before ref_before.jpg --after ref_after.jpg --input photo1.jpg photo2.jpg --out results
```

The results are saved as `results/<photo>_retouched.png`.

| Argument | Default | Description |
|:---|:---:|:---|
| `--before`, `--after` | required | The reference pair. Both photos must have the same size and be aligned. |
| `--input` | required | One or more photos to edit |
| `--out` | `results` | Output folder |
| `--strength` | `1.0` | Scales the edit: 0 is no edit, 1 is the reference edit |
| `--max_side` | `0` | Resizes larger photos to this longest side (0 keeps the size). Use 1024 if the GPU memory is not enough. |
| `--weights` | `weights/gp_retouch.pth` | Trained weights |
| `--device` | GPU if available | `cuda` or `cpu` |

---

## 2. Python API

```python
from gp_retouch import load_image, load_model, save_image

model  = load_model("weights/gp_retouch.pth", device="cuda")
before = load_image("ref_before.jpg", "cuda")
after  = load_image("ref_after.jpg", "cuda")

edit = model.fit(before, after)      # one solve
save_image(model.apply_edit(load_image("photo.jpg", "cuda"), edit), "result.png")
```

### Blend two edits

![Edit strength from 0 to 1.25 and the blend of two edits of the same reference photo](assets/control.png)

Two edits of the **same** reference photo share the same anchors, so their weights can be blended directly:

```python
from dataclasses import replace

e1, e2 = model.fit(before, after_1), model.fit(before, after_2)
b = 0.5
blend = replace(e1, w=b * e1.w + (1 - b) * e2.w, a=b * e1.a + (1 - b) * e2.a)
```

### Store edits of different references

The local part refers to its own reference photo. The global part has the same meaning for every reference, so edits fitted with the global part alone can be stored, scaled and averaged:

```python
edit = model.fit(before, after, local=False)      # edit.w: [516, 3], edit.a: None
```

`fit` also takes a boolean `mask` [H, W] that restricts the fit to a part of the reference photo, and another prior mean `w0` with its strength `gamma`, for example a stored edit:

```python
edit = model.fit(before, after, w0=w_stored, gamma=0.1)     # larger gamma: closer to w_stored
```

---

## 3. Training

```bash
python train.py --root /path/to/Retouch_Transfer_Dataset --out weights/gp_retouch.pth
```

The defaults are the settings of the paper and fit on one 11 GB GPU.

| Argument | Default | Description |
|:---|:---:|:---|
| `--root` | required | RTD folder |
| `--out` | `runs/gp_retouch.pth` | Where the weights are saved, every 1,000 steps |
| `--init` | `weights/metadc_inr.pth` | MetaDC-INR weights to start from |
| `--steps` | `20000` | Training steps |
| `--batch` | `4` | Tasks per step |
| `--lr` | `1e-4` | Learning rate of the network (Adam) |
| `--lr_prior` | `1e-2` | Learning rate of the prior strengths and the kernel width |
| `--warmup` | `400` | Warm-up steps, followed by cosine decay |
| `--seed` | `2026` | Random seed |

A new run gives slightly different numbers from the tables below. In the first steps, the linear system can occasionally be numerically singular. That step is then skipped (3 of 20,000 steps in our run).

---

## 4. Evaluation

```bash
python evaluate.py --dataset rtd  --root /path/to/Retouch_Transfer_Dataset
python evaluate.py --dataset iffi --root /path/to/IFFI-dataset-raw/test
```

| Argument | Default | Description |
|:---|:---:|:---|
| `--dataset` | `rtd` | `rtd` (1,342 tasks) or `iffi` (1,408 tasks) |
| `--root` | required | Dataset folder |
| `--weights` | `weights/gp_retouch.pth` | Trained weights |
| `--out` | `eval_<dataset>.json` | One record per task with all metrics |
| `--limit` | `0` | Evaluates only the first N tasks (0 is all) |

---

## Results

### Retouching transfer benchmark (RTD, 1,342 tasks)

Time and memory are per task on one NVIDIA RTX 2080 Ti at the native resolution of RTD (about 0.39 MP).

| Method | Adaptation | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE00 ↓ | ΔE76 ↓ | Time (s) ↓ | Memory (GB) ↓ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Input (no edit) | – | 16.55 | 0.6896 | 0.2681 | 14.829 | 20.727 | – | – |
| 3D LUT, regularized | least squares | 21.84 | 0.7965 | 0.1687 | 8.283 | 11.746 | 0.22 | 0.89 |
| VeraRetouch, released | feed-forward | 19.37 | 0.7411 | 0.2295 | 11.883 | 16.891 | **0.043** | 1.33 |
| VeraRetouch, retrained on RTD | feed-forward | 19.94 | 0.7680 | 0.2039 | 10.183 | 14.330 | **0.043** | 1.33 |
| INRetouch | 1,000 iterations | 23.45 | 0.8191 | 0.1497 | 7.457 | 10.742 | 6.10 | 3.28 |
| MetaDC-INR | 20 steps | 23.71 | 0.8292 | 0.1412 | 7.049 | 10.209 | 3.00 | 3.78 |
| MetaDC-INR | 100 steps | 23.99 | 0.8394 | 0.1324 | 6.870 | 9.982 | 14.74 | 3.78 |
| **GP-Retouch** | **one solve** | **24.75** | **0.8490** | **0.1263** | **6.475** | **9.423** | 0.273 | **0.87** |

### Instagram filters, outside the training domain (IFFI, 1,408 tasks)

No method is trained or tuned on these filters.

| Method | Adaptation | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE00 ↓ | ΔE76 ↓ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| Input (no edit) | – | 19.98 | 0.8876 | 0.1329 | 11.385 | 15.138 |
| 3D LUT, regularized | least squares | 25.82 | 0.9241 | 0.0626 | 5.477 | 7.286 |
| VeraRetouch, retrained on RTD | feed-forward | 21.40 | 0.9040 | 0.1274 | 10.327 | 14.057 |
| MetaDC-INR | 20 steps | 28.99 | 0.9454 | 0.0466 | 3.954 | 5.454 |
| **GP-Retouch** | **one solve** | 29.94 | 0.9481 | 0.0431 | 3.545 | 4.878 |
| MetaDC-INR | 100 steps | 31.15 | **0.9533** | 0.0350 | **3.136** | 4.340 |
| INRetouch | 1,000 iterations | **32.11** | 0.9505 | **0.0343** | 3.174 | **4.282** |

### Ablation on RTD

| Variant | PSNR ↑ | ΔE00 ↓ |
|:---|:---:|:---:|
| **GP-Retouch** | **24.75** | **6.475** |
| Without the local part | 24.63 | 6.568 |
| Colors only in the kernel | 24.72 | 6.513 |
| No gradient through the reference solve | 24.26 | 6.762 |
| Network frozen at the MetaDC-INR weights | 24.00 | 6.894 |
| No meta-training | 23.80 | 7.024 |

This repository contains the full model. The code of the compared methods and of the ablation variants is not included.

---

## Limitations

- **Colors missing from the reference pair** are extrapolated by the global part, which can be wrong. A reference photo with colors similar to your photos gives better results.
- **Edits far from the training presets,** such as Instagram filters, are fitted more accurately by 100 or more steps of test-time optimization, at a much higher cost.
- **Large photos:** 4 MP or more does not fit in 11 GB of GPU memory. Use `--max_side`.

---

## Citation

If you use this code, please cite:

```bibtex
@misc{kinli2026gpretouch,
  title  = {Closed-Form Retouching Transfer by Meta-Learning Gaussian-Process Color Transforms},
  author = {K{\i}nl{\i}, Furkan and {\"O}zcan, Bar{\i}{\c{s}}},
  year   = {2026},
  note   = {Under review},
  url    = {https://github.com/birdortyedi/gp-retouch}
}
```

GP-Retouch builds on the network and weights of MetaDC-INR:

```bibtex
@article{kinli2026metadcinr,
  title   = {{MetaDC-INR}: Meta-Learned Context Decoupling in Implicit Neural Representations for Photography Retouching Transfer},
  author  = {K{\i}nl{\i}, Furkan},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-80240-7}
}
```

## License

[CC BY-NC-SA 4.0](LICENSE), as MetaDC-INR.
