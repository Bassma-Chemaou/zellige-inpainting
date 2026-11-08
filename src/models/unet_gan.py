"""GAN d'inpainting : generateur U-Net + discriminateur PatchGAN (images 128x128)."""
import torch, torch.nn as nn


def _init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class Down(nn.Module):
    def __init__(self, cin, cout, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.LeakyReLU(0.2, True))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
                               nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x, skip):
        return torch.cat([self.f(x), skip], 1)


class UNetG(nn.Module):
    # Entree : image abimee (3) + masque (1) [+ bruit (1)] ; sortie : image (3) dans [-1, 1].
    # 5 niveaux : 128 -> 64 -> 32 -> 16 -> 8 -> 4
    def __init__(self, noise=True, base=64):
        super().__init__()
        self.noise = noise
        b = base
        self.d1 = Down(4 + int(noise), b, norm=False)
        self.d2 = Down(b, b * 2)
        self.d3 = Down(b * 2, b * 4)
        self.d4 = Down(b * 4, b * 8)
        self.d5 = Down(b * 8, b * 8)
        self.u1 = Up(b * 8, b * 8)
        self.u2 = Up(b * 16, b * 4)
        self.u3 = Up(b * 8, b * 2)
        self.u4 = Up(b * 4, b)
        self.out = nn.Sequential(nn.ConvTranspose2d(b * 2, 3, 4, 2, 1), nn.Tanh())
        self.apply(_init)

    def forward(self, img, mask, noise=None):
        parts = [img * (1 - mask), mask]
        if self.noise:
            parts.append(torch.randn_like(mask) if noise is None else noise)
        x = torch.cat(parts, 1)
        d1 = self.d1(x); d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3); d5 = self.d5(d4)
        y = self.u1(d5, d4); y = self.u2(y, d3); y = self.u3(y, d2); y = self.u4(y, d1)
        return self.out(y)


class PatchD(nn.Module):
    # PatchGAN 70x70 : renvoie une grille de logits (B, 1, 14, 14) pour une entree 128x128
    def __init__(self, cin=3, base=64):
        super().__init__()
        b = base
        self.f = nn.Sequential(
            nn.Conv2d(cin, b, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(b, b * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(b * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(b * 2, b * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(b * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(b * 4, b * 8, 4, 1, 1, bias=False), nn.BatchNorm2d(b * 8), nn.LeakyReLU(0.2, True),
            nn.Conv2d(b * 8, 1, 4, 1, 1))
        self.apply(_init)

    def forward(self, x):
        return self.f(x)


def compose(img, fake, mask):
    # Pixels connus recolles sur la sortie du generateur
    return img * (1 - mask) + fake * mask


# ---------- Interface commune : restore(img, mask, seed) ----------
import numpy as np


def make_restore(ckpt_path, device="cuda"):
    # Charge un checkpoint et renvoie restore(img, mask, seed) -> uint8 (H, W, 3)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    G = UNetG(noise=ck.get("noise", True)).to(device)
    G.load_state_dict(ck["G"])
    G.eval()

    @torch.no_grad()
    def restore(img, mask, seed=0):
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 127.5 - 1.0
        m = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32))
        x, m = x[None].to(device), m[None, None].to(device)
        g = torch.Generator(device=device).manual_seed(int(seed))
        n = torch.randn(m.shape, generator=g, device=device)
        out = compose(x, G(x, m, n), m)[0].clamp(-1, 1)
        return ((out + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()

    return restore
