"""GP-Retouch: retouching transfer as one closed-form Bayesian linear fit on meta-learned pixel features.

    y_p = x_p + f_p^T W,   f_p = [psi_p; kappa_p],   W_hat = (G + P)^-1 (B + P W_0)          (Oklab)

psi_p   = [x_p; 1] (x) [h_p; 1]   516 features: a per-pixel 3x4 affine color transform, linear in the INR features h_p
kappa_p = k(phi_p, u_m)           M <= 256 features: an RBF kernel against anchor pixels u_m of the reference image
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .color import oklab_to_rgb, rgb_to_oklab

torch.backends.cudnn.allow_tf32 = False      # exact float32 convolutions on newer GPUs (matmul TF32 is off by default)

HIDDEN = 128
N_PSI = 4 * (HIDDEN + 1)                # 516
N_ANCHORS, N_EMBED = 256, 4
AXIS_SCALE = (1.0, 0.35, 0.35)          # D: brings the Oklab axes to similar ranges
KERNEL_RIDGE, JITTER = 1e-3, 1e-10
CHUNK = 32768                           # pixels per chunk; limits the memory of the feature products


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(channels, channels // reduction, bias=False), nn.SiLU(), nn.Linear(channels // reduction, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean((2, 3)))[:, :, None, None]


class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies):
        super().__init__()
        self.register_buffer("freq_bands", 2 ** torch.linspace(0, num_frequencies - 1, num_frequencies), persistent=False)

    def forward(self, x, pixel_size=None):
        out = [x]
        for f in self.freq_bands:
            damp = 1.0 if pixel_size is None else torch.exp(-0.5 * (f * math.pi) ** 2 * pixel_size ** 2 / 12.0)
            out += [torch.sin(x * (f * math.pi)) * damp, torch.cos(x * (f * math.pi)) * damp]
        return torch.cat(out, 1)


@dataclass
class Edit:
    """An edit fitted to one reference pair. w: [516, 3] global block. a: [M, 3] local block (None: global part only)."""
    w: torch.Tensor
    a: torch.Tensor = None
    anchors: torch.Tensor = None         # [M, 7]
    ell: torch.Tensor = None             # kernel width


def chunks(n):
    return [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def affine_features(z, hh):
    """psi_p for z [n, 3] and hh = [h; 1] [n, 129] -> [n, 516]."""
    zh = torch.cat([z, z.new_ones(len(z), 1)], 1)
    return (zh[:, :, None] * hh[:, None, :]).reshape(len(z), N_PSI)


def rbf(phi, u, ell):
    d2 = (phi.pow(2).sum(1, keepdim=True) + u.pow(2).sum(1)[None] - 2 * phi @ u.T).clamp_min(0)
    return torch.exp(-d2 / (2 * ell * ell))


class GPRetouch(nn.Module):
    def __init__(self):
        super().__init__()
        d = HIDDEN
        # trunk of MetaDC-INR
        self.local_context = nn.Sequential(
            nn.Conv2d(3, d // 2, 3, padding=2, dilation=2, padding_mode="reflect"), nn.SiLU(),
            nn.Conv2d(d // 2, d // 2, 3, padding=4, dilation=4, padding_mode="reflect"), nn.SiLU(),
            nn.Conv2d(d // 2, d // 2, 3, padding=8, dilation=8, padding_mode="reflect"), SEBlock(d // 2), nn.SiLU(),
            nn.Conv2d(d // 2, d, 1))
        self.global_context = nn.Sequential(nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(), nn.Linear(192, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        self.rel_coord_pe, self.abs_coord_pe, self.color_pe = PositionalEncoding(10), PositionalEncoding(3), PositionalEncoding(8)
        self.film_gen = nn.Sequential(nn.Linear(2 * d, d * 2), nn.SiLU(), nn.Linear(d * 2, 6 * d))
        self.mlp_layer1, self.mlp_layer2 = nn.Linear(42 + 14 + 51 + 3, d * 2), nn.Linear(d * 2, d)
        # prior and kernel
        self.w0 = nn.Parameter(torch.zeros(N_PSI, 3))
        self.embed = nn.Linear(d, N_EMBED, bias=False)                                  # E
        self.log_mu, self.log_gamma = nn.Parameter(torch.tensor(math.log(1e-2))), nn.Parameter(torch.tensor(math.log(1e-2)))
        self.log_eta, self.log_c = nn.Parameter(torch.tensor(math.log(3e-2))), nn.Parameter(torch.tensor(math.log(2.0)))
        self.register_buffer("axis_scale", torch.tensor(AXIS_SCALE), persistent=False)

    # ---- pixel features ------------------------------------------------------------------------------------------
    def context(self, x):
        """The context CNNs, the only image-level modules -> local [N, 128], global [1, 128]."""
        return self.local_context(x)[0].permute(1, 2, 0).reshape(-1, HIDDEN), self.global_context(x)

    def inputs(self, x):
        """Everything per pixel for an image x [1, 3, H, W], before the MLP."""
        _, _, H, W = x.shape
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device), torch.linspace(-1, 1, W, device=x.device), indexing="ij")
        pe = torch.cat([self.rel_coord_pe(torch.zeros(1, 2, H, W, device=x.device)), self.abs_coord_pe(torch.stack([gx, gy])[None], pixel_size=0.02), self.color_pe(x)], 1)
        local, glob = self.context(x)
        return {"pe": pe[0].permute(1, 2, 0).reshape(H * W, -1), "z": rgb_to_oklab(x[0].permute(1, 2, 0).reshape(-1, 3)), "local": local, "global": glob, "size": (H, W)}

    def features(self, c, sl, local=None, glob=None):
        """INR features of the pixels in slice sl -> [h; 1] [n, 129]."""
        local, glob = c["local"] if local is None else local, c["global"] if glob is None else glob
        loc, d = local[sl], HIDDEN
        film = self.film_gen(torch.cat([loc, glob.expand(len(loc), -1)], 1))
        h = self.mlp_layer1(torch.cat([c["pe"][sl], c["z"][sl]], 1)); h = F.silu(h * (1.0 + film[:, :2 * d]) + film[:, 2 * d:4 * d])
        h = self.mlp_layer2(h); h = F.silu(h * (1.0 + film[:, 4 * d:5 * d]) + film[:, 5 * d:])
        return torch.cat([h, h.new_ones(len(h), 1)], 1)

    def embedding(self, z, hh):
        """phi_p = [D^-1 x_p; E h_p] [n, 7]."""
        return torch.cat([z / self.axis_scale, self.embed(hh[:, :-1])], 1)

    # ---- fit --------------------------------------------------------------------------------------------------------
    def select_anchors(self, z, seed):
        """Pixel indices of the anchors (medoids of a seeded k-means on the colors) and the median anchor spacing."""
        zs = (z / self.axis_scale).detach(); g = torch.Generator().manual_seed(seed)
        pick = torch.randperm(len(zs), generator=g)[:20000].to(z.device); sub = zs[pick]
        cen = sub[torch.randperm(len(sub), generator=g)[:N_ANCHORS].to(z.device)].clone()
        for _ in range(15):
            onehot = F.one_hot(torch.cdist(sub, cen).argmin(1), len(cen)).float(); n = onehot.sum(0)     # deterministic on the GPU
            cen = torch.where(n[:, None] > 0, onehot.T @ sub / n.clamp_min(1)[:, None], cen)
        idx = torch.unique(pick[torch.cdist(cen, sub).argmin(1)])
        d = torch.cdist(zs[idx], zs[idx], compute_mode="donot_use_mm_for_euclid_dist"); d.fill_diagonal_(float("inf"))
        return idx, float(d.min(1).values.median().clamp_min(1e-3))

    @torch.no_grad()
    def moments(self, x, y, seed=0, mask=None):
        """One pass over the reference pair. mask [H, W] (bool) restricts the fit to the pixels where the edit is known."""
        c = self.inputs(x); z = c["z"]; hh = torch.cat([self.features(c, s) for s in chunks(len(z))])
        r = rgb_to_oklab(y[0].permute(1, 2, 0).reshape(-1, 3)) - z
        if mask is not None:
            m = mask.reshape(-1); z, hh, r = z[m], hh[m], r[m]
        idx, spacing = self.select_anchors(z, seed); u = self.embedding(z[idx], hh[idx]); ell = self.log_c.exp() * spacing
        N, M = len(z), len(idx); new = lambda *s: torch.zeros(s, dtype=torch.float64, device=z.device)
        # products in float32 around the means, sums in float64
        mp, mh, tr, mr = new(N_PSI), new(HIDDEN + 1), new(), new(3)
        for s in chunks(N):
            p = affine_features(z[s], hh[s]); mp += p.sum(0).double(); mh += hh[s].sum(0).double(); tr += p.pow(2).sum().double(); mr += r[s].sum(0).double()
        mp, mh, mr = mp / N, mh / N, mr / N
        S = {"Gpp": new(N_PSI, N_PSI), "Bp": new(N_PSI, 3), "H": new(HIDDEN + 1, HIDDEN + 1), "Gpk": new(N_PSI, M), "Gkk": new(M, M), "Bk": new(M, 3)}
        for s in chunks(N):
            p = affine_features(z[s], hh[s]); q = p - mp.float(); g = hh[s] - mh.float(); k = rbf(self.embedding(z[s], hh[s]), u, ell)
            S["Gpp"] += (q.T @ q).double(); S["Bp"] += (q.T @ r[s]).double(); S["H"] += (g.T @ g).double()
            S["Gpk"] += (p.T @ k).double(); S["Gkk"] += (k.T @ k).double(); S["Bk"] += (k.T @ r[s]).double()
        S = {n: v / N for n, v in S.items()}
        S["Gpp"] += torch.outer(mp, mp); S["Bp"] += torch.outer(mp, mr); S["H"] += torch.outer(mh, mh)
        return S, {"scale": tr / N / N_PSI, "idx": idx, "spacing": spacing, "u": u, "z": z, "hh": hh, "r": r, "inputs": c}

    def solve(self, S, scale, Kuu, w0=None, gamma=None, local=True):
        """W_hat = (G + P)^-1 (B + P W_0): one Cholesky factorization for the three channels (float64) -> w [516, 3], a [M, 3]."""
        mu, eta = self.log_mu.exp().double(), self.log_eta.exp().double()
        gamma = self.log_gamma.exp().double() if gamma is None else gamma; w0 = (self.w0 if w0 is None else w0).double()
        eye = lambda n: torch.eye(n, dtype=torch.float64, device=Kuu.device); M = len(Kuu)
        A = S["Gpp"] + mu * torch.kron(eye(4), S["H"]) + (gamma * scale + JITTER) * eye(N_PSI); rhs = S["Bp"] + gamma * scale * w0
        if local:
            tau = S["Gkk"].diagonal().sum() / M
            C = S["Gkk"] + eta * tau * (Kuu.double() + KERNEL_RIDGE * eye(M)) + JITTER * tau * eye(M)
            A = torch.cat([torch.cat([A, S["Gpk"]], 1), torch.cat([S["Gpk"].T, C], 1)]); rhs = torch.cat([rhs, S["Bk"]])
        W = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
        return W[:N_PSI], (W[N_PSI:] if local else None)

    @torch.no_grad()
    def fit(self, before, after, seed=0, mask=None, w0=None, gamma=None, local=True):
        """Fit the edit of a reference pair (sRGB, [1, 3, H, W], [0, 1]).

        w0 [516, 3] and gamma replace the learned prior mean and its strength. local=False fits the global part alone;
        its w has the same meaning for every reference, so it can be stored, scaled, averaged and predicted."""
        S, m = self.moments(before, after, seed, mask); ell = self.log_c.exp() * m["spacing"]
        w, a = self.solve(S, m["scale"], rbf(m["u"], m["u"], ell), w0, gamma, local)
        return Edit(w, a, m["u"], ell) if local else Edit(w)

    # ---- render ------------------------------------------------------------------------------------------------------
    def render(self, z, hh, edit):
        out = z + affine_features(z, hh) @ edit.w
        return oklab_to_rgb(out if edit.a is None else out + rbf(self.embedding(z, hh), edit.anchors, edit.ell) @ edit.a)

    @torch.no_grad()
    def apply_edit(self, x, edit):
        """Apply a fitted edit to a photograph x [1, 3, H, W]."""
        c = self.inputs(x); y = torch.cat([self.render(c["z"][s], self.features(c, s), edit) for s in chunks(len(c["z"]))])
        return y.view(1, *c["size"], 3).permute(0, 3, 1, 2).clamp(0, 1)


def load_model(path="weights/gp_retouch.pth", device="cpu"):
    model = GPRetouch(); model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()
