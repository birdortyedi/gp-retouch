# GP-Retouch

Code for **Closed-Form Retouching Transfer by Meta-Learning Gaussian-Process Color Transforms**, Furkan Kınlı and Barış Özcan.

![One reference pair, the solved color transform, and four new images](assets/teaser.png)

GP-Retouch learns a retouching edit from one before/after photo pair and applies it to new photos. The edit is fitted with a single linear solve on meta-learned pixel features, without iterative optimization at test time.

![Overview: the matrix of the solve depends only on the reference input, and each edit needs one solve](assets/method.png)

```
y_p = x_p + f_p^T W          W_hat = (G + P)^-1 (B + P W_0)          (Oklab colors)
```

`W` has two parts. The **global part** (516 × 3) is an affine color transform for each pixel, linear in the network features. The **local part** (up to 256 × 3) is a Gaussian-process correction anchored at colors of the reference photo.

## Install

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.7.1, kornia 0.7.3, lpips 0.1.4 and scikit-image 0.24.0 on an NVIDIA RTX 2080 Ti. The code also runs on the CPU.

## Weights

Trained GP-Retouch weights are not part of this repository. Training starts from the public MetaDC-INR weights:

```bash
mkdir -p weights
curl -L -o weights/metadc_inr.pth https://github.com/birdortyedi/MetaDC-INR-retouching-transfer/raw/master/weights/meta_model_ft.pth
```

Then follow [Train](#train). The commands below expect the result in `weights/gp_retouch.pth`; `--weights` takes another path.

## Transfer an edit

```bash
python transfer.py --before ref_before.jpg --after ref_after.jpg --input photo1.jpg photo2.jpg --out results
```

`--strength 0.5` applies half of the edit. The two reference photos must have the same size and be aligned. The memory for the context features grows with the image size, so use `--max_side 1024` for large photos.

In Python:

```python
from gp_retouch import load_image, load_model, save_image

model = load_model("weights/gp_retouch.pth", device="cuda")
edit = model.fit(load_image("ref_before.jpg", "cuda"), load_image("ref_after.jpg", "cuda"))
save_image(model.apply_edit(load_image("photo.jpg", "cuda"), edit), "result.png")
```

## Store and combine edits

The local part refers to the reference photo, so it cannot be compared between references. The global part has the same meaning for every photo. Fit it alone to store, scale or average edits:

```python
edit = model.fit(before, after, local=False)      # edit.w: [516, 3], edit.a: None
```

`fit` also accepts another prior mean `w0` and its strength `gamma`, for example a stored edit:

```python
edit = model.fit(before, after, w0=w_stored, gamma=0.1)     # larger gamma: closer to w_stored
```

## Evaluate

```bash
python evaluate.py --dataset rtd  --root /path/to/Retouch_Transfer_Dataset
python evaluate.py --dataset iffi --root /path/to/IFFI-dataset-raw/test
```

| Dataset | Tasks | PSNR | SSIM | LPIPS | ΔE00 | ΔE76 |
|---|---|---|---|---|---|---|
| RTD | 1,342 | 24.75 | 0.8490 | 0.1263 | 6.475 | 9.423 |
| IFFI | 1,408 | 29.94 | 0.9481 | 0.0431 | 3.545 | 4.878 |

![Results on RTD: reference pair, input, 3D LUT, INRetouch, MetaDC-INR, GP-Retouch and ground truth](assets/results_rtd.jpg)

Expected folders:

```
Retouch_Transfer_Dataset/             the retouching transfer dataset of INRetouch
  Train/natural, Train/Presets/<preset>
  Benchmark/references_file.txt
  Benchmark/Test/natural, Benchmark/Test/Presets/<preset>
  Benchmark/Test_References/natural, Benchmark/Test_References/Presets/<preset>
IFFI-dataset-raw/test/                the Instagram filter dataset
  Original, <filter>
```

The datasets are not included and have their own terms. `data/iffi_pairs.csv` lists the target and reference photos used for IFFI.

## Train

```bash
python train.py --root /path/to/Retouch_Transfer_Dataset --out weights/gp_retouch.pth
```

The defaults are the settings of the paper: 20,000 steps, 4 tasks per step and seed 2026, on one 11 GB GPU. Training starts from the MetaDC-INR weights in `weights/metadc_inr.pth`. A new run gives slightly different numbers from the table above. In the first steps the linear system can occasionally be numerically singular, and that step is then skipped (3 of 20,000 steps in our run).

`python check.py` tests the fit and the training gradient on synthetic images in a few seconds on the CPU. It needs no dataset, only `weights/metadc_inr.pth`.

## Files

| File | Content |
|---|---|
| `gp_retouch/model.py` | network, anchors, solve and rendering |
| `train.py` | meta-training with the exact gradient through the solve |
| `evaluate.py` | RTD and IFFI benchmarks |
| `transfer.py` | transfer on your own photos |
| `check.py` | self-check on synthetic images |
| `data/iffi_pairs.csv` | target and reference photos of the IFFI benchmark |

## License

[CC BY-NC-SA 4.0](LICENSE), as MetaDC-INR, whose network and weights this work builds on.
