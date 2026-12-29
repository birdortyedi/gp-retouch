"""Benchmark on RTD or IFFI with the protocol of the paper. Writes one record per task.

python evaluate.py --dataset rtd --root /path/to/Retouch_Transfer_Dataset [--limit 20]
"""
import argparse, json, zlib

import numpy as np
import torch

from gp_retouch import load_image, load_model
from gp_retouch.metrics import Metrics
from gp_retouch.utils import iffi_tasks, rtd_tasks

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["rtd", "iffi"], default="rtd"); ap.add_argument("--root", required=True); ap.add_argument("--weights", default="weights/gp_retouch.pth")
ap.add_argument("--out", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args()
tasks, cap = (rtd_tasks(a.root), 0) if a.dataset == "rtd" else (iffi_tasks(a.root), 768)
model, metrics, recs = load_model(a.weights, a.device), Metrics(a.device), []
for t in tasks[:a.limit or None]:
    x, gt, before, after = (load_image(t[k], a.device, cap) for k in ("x", "gt", "before", "after"))
    if before.shape != after.shape:
        after = torch.nn.functional.interpolate(after, size=before.shape[2:], mode="bilinear", align_corners=False)
    edit = model.fit(before, after, seed=zlib.crc32(t["key"].encode()) & 0x7fffffff)
    recs.append({"image": t["image"], "preset": t["preset"], **metrics(model.apply_edit(x, edit), gt)})
    if len(recs) % 50 == 0 or len(recs) == len(tasks[:a.limit or None]):
        print(len(recs), "tasks:", ", ".join(f"{k} {np.mean([r[k] for r in recs]):.4f}" for k in ("psnr", "ssim", "lpips", "de00", "de76")), flush=True)
json.dump({"weights": a.weights, "dataset": a.dataset, "records": recs}, open(a.out or f"eval_{a.dataset}.json", "w"))
