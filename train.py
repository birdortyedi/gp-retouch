"""Meta-training through the closed-form solve. Defaults are the settings of the paper (20,000 steps, seed 2026, one 11 GB GPU).

python train.py --root /path/to/Retouch_Transfer_Dataset --out runs/gp_retouch.pth
"""
import argparse, math, os, zlib

import kornia
import numpy as np
import torch

from gp_retouch import load_image
from gp_retouch.model import Edit, GPRetouch, affine_features, chunks, rbf

STAT = ("Gpp", "Bp", "H", "Gpk", "Gkk", "Bk")


def loss_fn(pred, y):
    lab = (kornia.color.rgb_to_lab(pred) - kornia.color.rgb_to_lab(y)).pow(2).sum(1)
    return ((pred - y) ** 2 + 0.01 ** 2).sqrt().mean() + 0.2 * (1 - kornia.metrics.ssim(pred, y, window_size=5).mean()) + 0.05 * (lab + 1e-8).sqrt().mean()


def backprop_image(model, x, c, fn):
    """Backpropagates sum_s fn(features of chunk s, s) chunk by chunk, then once through the context CNNs."""
    L, G = c["local"].detach().requires_grad_(True), c["global"].detach().requires_grad_(True)
    for s in chunks(len(c["z"])):
        fn(model.features(c, s, L, G), s).backward()
    torch.autograd.backward(list(model.context(x)), [L.grad, G.grad])


def task_backward(model, xr, yr, xt, yt, seed, scale=1.0):
    """Meta-gradient of the target loss through the solve. The anchor indices and the scale s_bar are treated as constants."""
    S, m = model.moments(xr, yr, seed); z, hhr, r, idx, c = m["z"], m["hh"], m["r"], m["idx"], m["inputs"]; N = len(z)
    Sl = {k: S[k].clone().requires_grad_(True) for k in STAT}; u = m["u"].clone().requires_grad_(True); ell = lambda: model.log_c.exp() * m["spacing"]
    w, a = model.solve(Sl, m["scale"], rbf(u, u, ell())); wl, al = (t.detach().requires_grad_(True) for t in (w, a))
    # target image: loss -> pixels -> network, W, anchors, kernel width
    with torch.no_grad():
        ct = model.inputs(xt); e = Edit(wl, al, u, ell()); pred = torch.cat([model.render(ct["z"][s], model.features(ct, s), e) for s in chunks(len(ct["z"]))])
    pred = pred.view(1, *ct["size"], 3).permute(0, 3, 1, 2).requires_grad_(True); loss = loss_fn(pred, yt) * scale; loss.backward(); g = pred.grad[0].permute(1, 2, 0).reshape(-1, 3)
    backprop_image(model, xt, ct, lambda hh, s: (model.render(ct["z"][s], hh, Edit(wl, al, u, ell())) * g[s]).sum())
    # solve: W -> moments, K_uu, prior
    torch.autograd.backward([w, a], [wl.grad, al.grad]); gS = {k: Sl[k].grad.float() for k in STAT}
    kernel_terms = lambda p, k, s: (gS["Gpk"] * (p.T @ k)).sum() + (gS["Gkk"] * (k.T @ k)).sum() + (gS["Bk"] * (k.T @ r[s])).sum()
    # reference image: moments -> anchors, then moments and anchors -> network
    u2 = m["u"].clone().requires_grad_(True)
    for s in chunks(N):
        (kernel_terms(affine_features(z[s], hhr[s]), rbf(model.embedding(z[s], hhr[s]).detach(), u2, ell().detach()), s) / N).backward()
    gu = u.grad + u2.grad

    def reference_terms(hh, s):
        p = affine_features(z[s], hh); k = rbf(model.embedding(z[s], hh), m["u"], ell())
        out = ((gS["Gpp"] * (p.T @ p)).sum() + (gS["Bp"] * (p.T @ r[s])).sum() + (gS["H"] * (hh.T @ hh)).sum() + kernel_terms(p, k, s)) / N
        inside = (idx >= s.start) & (idx < s.stop); j = idx[inside] - s.start
        return out + (model.embedding(z[s][j], hh[j]) * gu[inside]).sum()
    backprop_image(model, xr, c, reference_terms)
    return float(loss) / scale


def init_from_metadc(path):
    """MetaDC-INR weights for the trunk; the three added Oklab inputs start at zero."""
    model = GPRetouch(); sd = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=True).items() if not k.startswith("mlp_head") and "freq_bands" not in k}
    w = sd.pop("mlp_layer1.weight"); missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) == {"mlp_layer1.weight", "w0", "embed.weight", "log_mu", "log_gamma", "log_eta", "log_c"}, (missing, unexpected)
    with torch.no_grad():
        model.mlp_layer1.weight.zero_(); model.mlp_layer1.weight[:, :w.shape[1]] = w; model.embed.weight.normal_(0, 1e-3)
    return model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="runs/gp_retouch.pth"); ap.add_argument("--init", default="weights/metadc_inr.pth")
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr_prior", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=400); ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    nat, pre = os.path.join(a.root, "Train", "natural"), os.path.join(a.root, "Train", "Presets"); photos, presets = sorted(os.listdir(nat)), sorted(os.listdir(pre)); load = lambda *p: load_image(os.path.join(*p), a.device)
    model = init_from_metadc(a.init).to(a.device).eval(); prior = [p for n, p in model.named_parameters() if n.startswith("log_")]; rest = [p for n, p in model.named_parameters() if not n.startswith("log_")]
    opt = torch.optim.Adam([{"params": rest}, {"params": prior}], lr=a.lr); losses = []
    for t in range(a.steps):
        f = (t + 1) / a.warmup if t < a.warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * (t - a.warmup) / max(a.steps - a.warmup, 1)))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * f, a.lr_prior * f; opt.zero_grad()
        try:
            for _ in range(a.batch):
                p = presets[rng.integers(len(presets))]; i, j = (photos[k] for k in rng.choice(len(photos), 2, replace=False))
                losses.append(task_backward(model, load(nat, i), load(pre, p, i), load(nat, j), load(pre, p, j), zlib.crc32(f"{p}|{i}|{j}".encode()) & 0x7fffffff, 1 / a.batch))
        except torch.linalg.LinAlgError:
            print(f"step {t + 1}: the system was not positive definite, step skipped", flush=True); continue
        if not math.isfinite(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))):
            print(f"step {t + 1}: non-finite gradient, step skipped", flush=True); continue
        opt.step()
        if (t + 1) % 25 == 0 or t + 1 == a.steps:
            print(f"step {t + 1} loss {np.mean(losses):.4f} mu {float(model.log_mu.exp()):.2e} gamma {float(model.log_gamma.exp()):.2e} eta {float(model.log_eta.exp()):.2e} c {float(model.log_c.exp()):.2f}", flush=True); losses = []
        if (t + 1) % 1000 == 0 or t + 1 == a.steps:
            torch.save(model.state_dict(), a.out)


if __name__ == "__main__":
    main()
