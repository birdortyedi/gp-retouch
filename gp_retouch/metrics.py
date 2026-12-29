"""PSNR, SSIM, LPIPS, CIEDE2000 and CIE76, as reported in the paper. Images are sRGB [1, 3, H, W] in [0, 1]."""
import math

import kornia
import torch
from skimage.metrics import structural_similarity


def ciede2000(lab1, lab2):
    """Sharma, Wu and Dalal (2005), kL = kC = kH = 1. Inputs [..., 3]."""
    L1, a1, b1 = lab1.double().unbind(-1); L2, a2, b2 = lab2.double().unbind(-1)
    C1, C2 = torch.hypot(a1, b1), torch.hypot(a2, b2); Cb7 = ((C1 + C2) / 2) ** 7
    G = 0.5 * (1 - torch.sqrt(Cb7 / (Cb7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = torch.hypot(a1p, b1), torch.hypot(a2p, b2)
    h1p = torch.where((a1p == 0) & (b1 == 0), torch.zeros_like(a1p), torch.rad2deg(torch.atan2(b1, a1p)) % 360)
    h2p = torch.where((a2p == 0) & (b2 == 0), torch.zeros_like(a2p), torch.rad2deg(torch.atan2(b2, a2p)) % 360)
    dLp, dCp = L2 - L1, C2p - C1p
    zero = (C1p * C2p) == 0
    dh = h2p - h1p; dh = torch.where(dh > 180, dh - 360, torch.where(dh < -180, dh + 360, dh)); dh = torch.where(zero, torch.zeros_like(dh), dh)
    dHp = 2 * torch.sqrt(C1p * C2p) * torch.sin(torch.deg2rad(dh) / 2)
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs, hd = h1p + h2p, (h1p - h2p).abs()
    hbp = torch.where(zero, hs, torch.where(hd <= 180, hs / 2, torch.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    r = torch.deg2rad
    T = 1 - 0.17 * torch.cos(r(hbp - 30)) + 0.24 * torch.cos(r(2 * hbp)) + 0.32 * torch.cos(r(3 * hbp + 6)) - 0.20 * torch.cos(r(4 * hbp - 63))
    dtheta = 30 * torch.exp(-(((hbp - 275) / 25) ** 2))
    Cbp7 = Cbp ** 7; RC = 2 * torch.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7))
    SL = 1 + 0.015 * (Lbp - 50) ** 2 / torch.sqrt(20 + (Lbp - 50) ** 2); SC = 1 + 0.045 * Cbp; SH = 1 + 0.015 * Cbp * T
    RT = -torch.sin(r(2 * dtheta)) * RC
    tL, tC, tH = dLp / SL, dCp / SC, dHp / SH
    return torch.sqrt((tL ** 2 + tC ** 2 + tH ** 2 + RT * tC * tH).clamp_min(0))


class Metrics:
    def __init__(self, device):
        import lpips
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device)

    @torch.no_grad()
    def __call__(self, out, gt):
        mse = float(((out - gt) ** 2).mean()); a, b = (t[0].permute(1, 2, 0).cpu().numpy() for t in (out, gt))
        la, lb = (kornia.color.rgb_to_lab(t).permute(0, 2, 3, 1) for t in (out, gt))
        return {"psnr": 10 * math.log10(1 / mse) if mse > 1e-10 else 50.0, "ssim": float(structural_similarity(a, b, data_range=1.0, channel_axis=2)), "lpips": float(self.lpips(out * 2 - 1, gt * 2 - 1)),
                "de00": float(ciede2000(la, lb).mean()), "de76": float((la - lb).pow(2).sum(-1).add(1e-8).sqrt().mean())}
