"""Self-check on synthetic images, a few seconds on the CPU, no dataset needed:  python check.py

Uses weights/gp_retouch.pth if it is there, otherwise the starting point of the training (weights/metadc_inr.pth)."""
import os

import torch

import train
from gp_retouch import Edit, load_model
from gp_retouch.model import KERNEL_RIDGE, N_PSI, affine_features, rbf

torch.manual_seed(0); model = load_model() if os.path.exists("weights/gp_retouch.pth") else train.init_from_metadc("weights/metadc_inr.pth").eval()
smooth = lambda: torch.nn.functional.interpolate(torch.rand(1, 3, 9, 12), size=(72, 96), mode="bicubic").clamp(0, 1)
grade = lambda x: (x ** 0.8 * torch.tensor([1.05, 0.98, 0.9]).view(1, 3, 1, 1)).clamp(0, 1)
before, x = smooth(), smooth(); after, gt = grade(before), grade(x); edit = model.fit(before, after)

err0, err = float((x - gt).abs().mean()), float((model.apply_edit(x, edit) - gt).abs().mean())
print(f"1. mean error on a new image: {err0:.4f} before, {err:.4f} after the transfer"); assert err < 0.5 * err0

err = float((model.apply_edit(x, Edit(0 * edit.w)) - x).abs().max()); print(f"2. zero edit returns the input: {err:.1e}"); assert err < 1e-3

S, m = model.moments(before, after); z, hh = m["z"], m["hh"]; Kuu = rbf(m["u"], m["u"], edit.ell).double(); w, a = edit.w.double(), edit.a.double()
p, k = affine_features(z, hh).double(), rbf(model.embedding(z, hh), m["u"], edit.ell).double(); r = m["r"].double() - p @ w - k @ a; e = lambda t: t.exp().double()
gw = -p.T @ r / len(z) + e(model.log_mu) * torch.kron(torch.eye(4).double(), hh.double().T @ hh.double() / len(z)) @ w + e(model.log_gamma) * m["scale"] * (w - model.w0.double())
ga = -k.T @ r / len(z) + e(model.log_eta) * k.pow(2).sum() / len(z) / len(a) * (Kuu + KERNEL_RIDGE * torch.eye(len(a))) @ a
res = float(torch.cat([gw, ga]).detach().norm() / (torch.cat([p, k], 1).T @ m["r"].double() / len(z)).norm()); print(f"3. the fit minimizes the regularized error: relative gradient {res:.1e}"); assert res < 1e-3

args = before, after, x, gt, 0; model.zero_grad(); train.task_backward(model, *args); g = {n: q.grad.clone() for n, q in model.named_parameters()}; norm = sum(float(v.pow(2).sum()) for v in g.values()) ** 0.5


def shifted_loss(s):
    with torch.no_grad():
        for n, q in model.named_parameters():
            q.add_(s * g[n] / norm)
        v = float(train.loss_fn(model.apply_edit(x, model.fit(before, after)), gt))
        for n, q in model.named_parameters():
            q.sub_(s * g[n] / norm)
    return v


fd = (shifted_loss(1e-3) - shifted_loss(-1e-3)) / 2e-3; print(f"4. meta-gradient through the solve: {norm:.4f}, finite difference {fd:.4f}"); assert abs(fd - norm) < 0.1 * norm
print("all checks passed")
