"""sRGB <-> Oklab (Ottosson, 2020). Colors are the last dimension, sRGB in [0, 1]."""
import torch

_M1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_M1I, _M2I = torch.linalg.inv(_M1.double()).float(), torch.linalg.inv(_M2.double()).float()


def rgb_to_oklab(x):
    lin = torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)
    lms = lin @ _M1.to(x).T
    return (torch.sign(lms) * lms.abs().clamp(min=1e-12) ** (1 / 3)) @ _M2.to(x).T


def oklab_to_rgb(z):
    """Clamped to [0, 1]."""
    lin = (((z @ _M2I.to(z).T) ** 3) @ _M1I.to(z).T).clamp(0, 1)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)
