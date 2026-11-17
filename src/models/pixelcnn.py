"""PixelCNN (gated, convolutions masquées) sur la grille de codes du VQ-VAE.

Problème du PixelCNN standard : il ne voit que les codes situés AVANT la case
courante (ordre ligne par ligne). Pour restaurer, il faut aussi le contexte
connu situé APRÈS. Solution utilisée ici (en plus du masque en entrée, comme
demandé dans le sujet) :

  - flux causal  : codes (vrais pendant l'entraînement, déjà échantillonnés à
                   l'inférence) -> convolutions masquées de type A puis B ;
  - flux de contexte (non causal) : codes de l'image ABÎMÉE, avec un jeton
                   « manquant » dans la zone masquée + le masque comme canal ;
                   ses features sont ajoutées dans chaque bloc.

La perte n'est calculée que sur les cases masquées.
Limite connue (à citer dans le rapport) : le « blind spot » des convolutions
masquées simples et l'échantillonnage séquentiel (une passe par code).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Conv2d):
    """Convolution masquée. Type A : exclut la case courante. Type B : l'inclut."""

    def __init__(self, mask_type, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert mask_type in ("A", "B")
        kh, kw = self.kernel_size
        m = torch.ones_like(self.weight)
        m[:, :, kh // 2, kw // 2 + (mask_type == "B"):] = 0
        m[:, :, kh // 2 + 1:] = 0
        self.register_buffer("mask", m)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)


class GatedBlock(nn.Module):
    def __init__(self, ch, cond_ch, k=3):
        super().__init__()
        self.conv = MaskedConv2d("B", ch, 2 * ch, k, padding=k // 2)
        self.cond = nn.Conv2d(cond_ch, 2 * ch, 1)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x, c, cp=None):
        """cp : projection du contexte déjà calculée (self.cond(c)), pour ne pas la refaire à chaque pas."""
        a, b = (self.conv(x) + (self.cond(c) if cp is None else cp)).chunk(2, dim=1)
        return x + self.out(torch.tanh(a) * torch.sigmoid(b))


class ContextEncoder(nn.Module):
    """Flux non causal : voit toute la grille de codes de l'image abîmée + masque."""

    def __init__(self, K, emb=64, ch=128):
        super().__init__()
        self.K = K
        self.emb = nn.Embedding(K + 1, emb)  # K = jeton « manquant »
        self.net = nn.Sequential(
            nn.Conv2d(emb + 1, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, cond_codes, mask):
        c = torch.where(mask, torch.full_like(cond_codes, self.K), cond_codes)
        x = torch.cat([self.emb(c).permute(0, 3, 1, 2), mask.unsqueeze(1).float()], 1)
        return self.net(x)


class PixelCNN(nn.Module):
    def __init__(self, K=512, ch=128, n_blocks=12, k=3, use_mask=True):
        super().__init__()
        self.K, self.use_mask = K, use_mask
        self.emb = nn.Embedding(K, ch)
        self.first = MaskedConv2d("A", ch, ch, 7, padding=3)
        self.ctx = ContextEncoder(K, ch=ch)
        self.blocks = nn.ModuleList([GatedBlock(ch, ch, k) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 1), nn.ReLU(), nn.Conv2d(ch, K, 1))

    def context(self, cond_codes, mask):
        """Features du flux de contexte (constantes pendant l'échantillonnage)."""
        if not self.use_mask:  # ablation : pas de masque en entrée
            mask = torch.zeros_like(mask)
        return self.ctx(cond_codes, mask)

    @property
    def receptive_rows(self):
        """Nombre de lignes situées au-dessus d'une case dont dépend sa prédiction (flux causal)."""
        return self.first.kernel_size[0] // 2 + sum(b.conv.kernel_size[0] // 2 for b in self.blocks)

    def project(self, c):
        """Projections du contexte pour chaque bloc (constantes pendant l'échantillonnage)."""
        return [b.cond(c) for b in self.blocks]

    def decode(self, codes, c, cp=None):
        """Flux causal à partir de features de contexte déjà calculées. Retourne (B,K,h,w)."""
        x = self.first(self.emb(codes).permute(0, 3, 1, 2))
        for i, blk in enumerate(self.blocks):
            x = blk(x, c, None if cp is None else cp[i])
        return self.head(x)

    def forward(self, codes, cond_codes, mask):
        """codes, cond_codes : (B,h,w) long ; mask : (B,h,w) bool (True = manquant).
        Retourne les logits (B,K,h,w)."""
        return self.decode(codes, self.context(cond_codes, mask))


def masked_ce(logits, target, mask):
    """Entropie croisée moyenne sur les cases masquées uniquement."""
    ce = F.cross_entropy(logits, target, reduction="none")
    mf = mask.float()
    return (ce * mf).sum() / mf.sum().clamp(min=1)


def _top_k_filter(logits, k):
    if k is None or k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = torch.topk(logits, k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


# --------------------------------------------------------------------------
# Restauration
# --------------------------------------------------------------------------
class VQRestorer:
    """VQ-VAE + PixelCNN -> propositions de complétion.

    Convention du projet : img uint8 (H,W,3) RGB ; mask (H,W), 1 = manquant.
    """

    def __init__(self, vqvae, pixelcnn, device=None, temperature=1.0, top_k=20, size=128, use_amp=True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vq = vqvae.to(self.device).eval()
        self.pcnn = pixelcnn.to(self.device).eval()
        self.temperature, self.top_k, self.size = temperature, top_k, size
        self.use_amp = use_amp and self.device.type == "cuda"      # fp16 sur GPU : échantillonnage plus rapide
        self.down = getattr(vqvae, "down", 4)

    @torch.no_grad()
    def restore_batch(self, img, mask, seeds):
        """Une proposition par graine. Retourne une liste d'images uint8 (H,W,3)."""
        import cv2
        H0, W0 = img.shape[:2]
        s = self.size
        im = img if (H0, W0) == (s, s) else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
        mk = (mask > 0).astype(np.uint8)
        mk = mk if (H0, W0) == (s, s) else cv2.resize(mk, (s, s), interpolation=cv2.INTER_NEAREST)

        x = torch.from_numpy(im).float().permute(2, 0, 1).unsqueeze(0).to(self.device) / 127.5 - 1
        m = torch.from_numpy(mk).float()[None, None].to(self.device)
        dam_codes = self.vq.encode_codes(x * (1 - m))                   # (1,h,w)
        mc = F.max_pool2d(m, self.down)[:, 0] > 0                       # (1,h,w) bool
        B = len(seeds)
        codes = dam_codes.repeat(B, 1, 1).clone()
        cond, mcb = dam_codes.repeat(B, 1, 1), mc.repeat(B, 1, 1)
        gens = []
        for sd in seeds:
            g = torch.Generator(device=self.device)
            g.manual_seed(int(sd))
            gens.append(g)

        h, w = mc.shape[1:]
        positions = mc[0].nonzero().tolist()                             # ordre ligne par ligne
        c = self.pcnn.context(cond, mcb)                                 # calculé une seule fois
        cp = self.pcnn.project(c)                                        # idem pour chaque bloc
        R = self.pcnn.receptive_rows
        for i, j in positions:
            # flux causal : la case (i, j) ne dépend que des R lignes au-dessus et de la sienne -> on ne calcule que cette fenêtre
            lo = max(0, i - R)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                lg = self.pcnn.decode(codes[:, lo:i + 1], None, [t[:, :, lo:i + 1] for t in cp])[:, :, i - lo, j]
            logits = lg.float() / self.temperature
            logits = _top_k_filter(logits, self.top_k)
            gumbel = torch.stack([
                -torch.log(-torch.log(torch.rand(self.pcnn.K, generator=g, device=self.device).clamp(1e-10, 1 - 1e-10)))
                for g in gens])
            codes[:, i, j] = (logits + gumbel).argmax(-1)

        dec = self.vq.decode_codes(codes)                                # (B,3,s,s) dans [-1,1]
        outs = []
        for b in range(B):
            o = ((dec[b].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
            if (H0, W0) != (s, s):
                o = cv2.resize(o, (W0, H0), interpolation=cv2.INTER_CUBIC)
            keep = (mask > 0)[..., None]
            outs.append(np.where(keep, o, img).astype(np.uint8))         # on recolle les pixels connus
        return outs

    def restore(self, img, mask, seed=0):
        return self.restore_batch(img, mask, [seed])[0]


_DEFAULT = None


def load_restorer(vq_ckpt, pcnn_ckpt, device=None, **kw):
    """Charge deux checkpoints (dict {'config':..., 'model':...}) et fixe le restaurateur par défaut."""
    from .vqvae import VQVAE
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    a = torch.load(vq_ckpt, map_location=dev, weights_only=False)
    b = torch.load(pcnn_ckpt, map_location=dev, weights_only=False)
    vq = VQVAE(**a["config"]); vq.load_state_dict(a["model"])
    pc = PixelCNN(**b["config"]); pc.load_state_dict(b["model"])
    r = VQRestorer(vq, pc, dev, **kw)
    set_default_restorer(r)
    return r


def set_default_restorer(r):
    global _DEFAULT
    _DEFAULT = r


def restore(img, mask, seed=0):
    """Interface commune de l'équipe : restore(img, mask, seed) -> uint8 (H,W,3)."""
    assert _DEFAULT is not None, "Appelle load_restorer(...) ou set_default_restorer(...) d'abord."
    return _DEFAULT.restore(img, mask, seed)


def make_restore(vq_ckpt, pcnn_ckpt, device=None, **kw):
    """Même interface que unet_gan.make_restore (démo Gradio) : renvoie restore(img, mask, seed)."""
    return load_restorer(vq_ckpt, pcnn_ckpt, device=device, **kw).restore
