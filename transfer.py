"""Transfer the edit of one before/after pair to new photographs.

python transfer.py --before ref_before.jpg --after ref_after.jpg --input photo1.jpg photo2.jpg --out results/ [--strength 0.5]
"""
import argparse, dataclasses, os

import torch

from gp_retouch import load_image, load_model, save_image

ap = argparse.ArgumentParser(); ap.add_argument("--before", required=True); ap.add_argument("--after", required=True); ap.add_argument("--input", nargs="+", required=True)
ap.add_argument("--out", default="results"); ap.add_argument("--strength", type=float, default=1.0, help="scales the edit: 0 = no edit, 1 = the reference edit")
ap.add_argument("--max_side", type=int, default=0, help="resize larger images (0: keep)"); ap.add_argument("--weights", default="weights/gp_retouch.pth"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
model = load_model(a.weights, a.device); load = lambda p: load_image(p, a.device, a.max_side)
edit = model.fit(load(a.before), load(a.after)); edit = dataclasses.replace(edit, w=a.strength * edit.w, a=a.strength * edit.a)
for p in a.input:
    out = os.path.join(a.out, os.path.splitext(os.path.basename(p))[0] + "_retouched.png"); save_image(model.apply_edit(load(p), edit), out); print(out)
