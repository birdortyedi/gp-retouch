import csv
import os

import numpy as np
import torch
from PIL import Image


def load_image(path, device="cpu", max_side=0):
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size); img = img.resize((int(img.width * s), int(img.height * s)), Image.Resampling.BILINEAR)
    return (torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].float() / 255).to(device)


def save_image(x, path):
    Image.fromarray((x[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(path)


def rtd_tasks(root):
    """RTD benchmark: 61 targets x 22 presets = 1,342 tasks. key seeds the anchor selection."""
    b = os.path.join(root, "Benchmark"); pairs = [r for r in csv.reader(open(os.path.join(b, "references_file.txt"))) if r]
    presets = sorted(os.listdir(os.path.join(b, "Test", "Presets")))
    return [dict(key=f"{t}|{r}|{p}", image=t, preset=p, x=os.path.join(b, "Test", "natural", t), gt=os.path.join(b, "Test", "Presets", p, t),
                 before=os.path.join(b, "Test_References", "natural", r), after=os.path.join(b, "Test_References", "Presets", p, r)) for t, r in ((a.strip(), c.strip()) for a, c in pairs) for p in presets]


def iffi_tasks(root, pairs=os.path.join(os.path.dirname(__file__), "..", "data", "iffi_pairs.csv")):
    """IFFI: 88 targets x 16 filters = 1,408 tasks with the reference pairing of MetaDC-INR."""
    filters = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and d != "Original")
    return [dict(key=f"{t}|{f}", image=t, preset=f, x=os.path.join(root, "Original", t), gt=os.path.join(root, f, t), before=os.path.join(root, "Original", r), after=os.path.join(root, f, r))
            for t, r in csv.reader(open(pairs)) for f in filters]
