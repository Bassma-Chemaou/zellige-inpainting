"""VQ-VAE pour images 128x128 (grille de codes 32x32).

Entrées/sorties en [-1, 1]. Le codebook peut être mis à jour par la perte
(version du sujet) ou par moyenne mobile exponentielle (EMA, plus stable).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1),
            nn.ReLU(), nn.Conv2d(ch, ch, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class VectorQuantizer(nn.Module):
    """Quantification vectorielle avec straight-through.

    ema=False : perte de codebook + beta * perte d'engagement (sujet).
    ema=True  : codebook mis à jour par EMA (recommandé contre l'effondrement).
    """

    def __init__(self, K=512, D=64, beta=0.25, ema=True, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.beta, self.ema = K, D, beta, ema
        self.decay, self.eps = decay, eps
        self.e = nn.Embedding(K, D)
        self.e.weight.data.uniform_(-1 / K, 1 / K)
        if ema:
            self.e.weight.requires_grad_(False)
            self.register_buffer("cluster_size", torch.zeros(K))
            self.register_buffer("embed_avg", self.e.weight.data.clone())

    def forward(self, z):  # z : (B, D, h, w)
        B, D, h, w = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, D)
        idx = torch.cdist(zf, self.e.weight).argmin(1)
        zq = self.e(idx).view(B, h, w, D).permute(0, 3, 1, 2)

        if self.ema and self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).type(zf.dtype)
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ zf, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                size = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.e.weight.data.copy_(self.embed_avg / size.unsqueeze(1))
            loss = self.beta * F.mse_loss(z, zq.detach())
        elif self.ema:
            loss = self.beta * F.mse_loss(z, zq.detach())
        else:
            loss = F.mse_loss(zq, z.detach()) + self.beta * F.mse_loss(z, zq.detach())

        zq = z + (zq - z).detach()  # straight-through
        return zq, loss, idx.view(B, h, w)

    @torch.no_grad()
    def init_from_batch(self, z_batch):
        """Initialisation pilotée par les données : K sorties d'encodeur tirées au hasard."""
        zf = z_batch.permute(0, 2, 3, 1).reshape(-1, self.D)
        pick = zf[torch.randint(0, len(zf), (self.K,), device=zf.device)]
        self.e.weight.data.copy_(pick)
        if self.ema:
            self.embed_avg.data.copy_(pick)
            self.cluster_size.data.fill_(1.0)

    @torch.no_grad()
    def reset_dead_codes(self, z_batch, min_frac=0.01):
        """Réinitialise les codes quasi inutilisés avec des sorties de l'encodeur.

        Un code est « mort » si son usage moyen (EMA) est inférieur à `min_frac` x l'usage moyen d'un code.
        (Version précédente : seuil relatif à la somme des usages, donc ~50 % des codes réinitialisés
        à chaque passage -> entraînement instable. Corrigé.)"""
        if not self.ema:
            return 0
        dead = (self.cluster_size < min_frac * self.cluster_size.mean()).nonzero().flatten()
        if len(dead) == 0:
            return 0
        zf = z_batch.permute(0, 2, 3, 1).reshape(-1, self.D)
        pick = zf[torch.randint(0, len(zf), (len(dead),), device=zf.device)]
        self.e.weight.data[dead] = pick
        self.embed_avg.data[dead] = pick
        self.cluster_size.data[dead] = self.cluster_size.mean()
        return len(dead)


class VQVAE(nn.Module):
    def __init__(self, K=512, D=64, hidden=128, n_res=2, beta=0.25, ema=True, in_ch=3):
        super().__init__()
        self.K, self.D = K, D
        self.down = 4  # facteur de réduction : 128 -> 32
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, hidden // 2, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(hidden // 2, hidden, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            *[ResBlock(hidden) for _ in range(n_res)], nn.ReLU(),
            nn.Conv2d(hidden, D, 1),
        )
        self.vq = VectorQuantizer(K, D, beta, ema)
        self.decoder = nn.Sequential(
            nn.Conv2d(D, hidden, 3, padding=1),
            *[ResBlock(hidden) for _ in range(n_res)], nn.ReLU(),
            nn.ConvTranspose2d(hidden, hidden // 2, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(hidden // 2, in_ch, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, x):
        z = self.encoder(x)
        zq, vq_loss, idx = self.vq(z)
        return self.decoder(zq), vq_loss, idx

    @torch.no_grad()
    def encode_codes(self, x):
        """x : (B,3,H,W) dans [-1,1] -> (B,h,w) entiers."""
        return self.vq(self.encoder(x))[2]

    @torch.no_grad()
    def decode_codes(self, idx):
        """idx : (B,h,w) entiers -> (B,3,H,W) dans [-1,1]."""
        zq = self.vq.e(idx).permute(0, 3, 1, 2)
        return self.decoder(zq)


@torch.no_grad()
def codebook_usage(model, loader, device):
    """Retourne (utilisation en %, perplexité, histogramme des codes)."""
    model.eval()
    hist = torch.zeros(model.K, device=device)
    for x in loader:
        x = x[0] if isinstance(x, (list, tuple)) else x
        idx = model.encode_codes(x.to(device))
        hist += torch.bincount(idx.flatten(), minlength=model.K).float()
    p = hist / hist.sum()
    perplexity = torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()
    return (hist > 0).float().mean().item() * 100, perplexity, hist.cpu().numpy()
