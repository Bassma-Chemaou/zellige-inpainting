"""Figures pour les notebooks 04 et 05 (matplotlib)."""
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg") if not hasattr(matplotlib, "_called_from_notebook") else None
import matplotlib.pyplot as plt

from .train_vqvae import psnr_t


def plot_vqvae_history(hist, path=None):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(ep, [h["loss"] for h in hist]); ax[0].set_title("Perte d'entraînement")
    ax[1].plot(ep, [h["val_psnr"] for h in hist], color="tab:green"); ax[1].set_title("PSNR de reconstruction (val, dB)")
    ax[2].plot(ep, [h["codes_utilises_pct"] for h in hist], label="% codes utilisés")
    ax2 = ax[2].twinx(); ax2.plot(ep, [h["perplexite"] for h in hist], color="tab:red", label="perplexité")
    ax[2].set_title("Santé du codebook"); ax[2].set_ylim(0, 105)
    for a in ax:
        a.set_xlabel("époque"); a.grid(alpha=.3)
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


def plot_codebook_hist(hist_counts, path=None):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(len(hist_counts)), np.sort(hist_counts)[::-1])
    ax.set_yscale("log"); ax.set_xlabel("codes (triés)"); ax.set_ylabel("occurrences")
    ax.set_title("Utilisation du codebook (un effondrement = quelques barres seulement)")
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


@torch.no_grad()
def recon_figure(model, imgs, device, n=8, path=None):
    """Ligne 1 : originales ; ligne 2 : reconstructions (avec PSNR)."""
    model.eval()
    x = torch.from_numpy(imgs[:n].astype(np.float32) / 127.5 - 1).permute(0, 3, 1, 2).to(device)
    rec = model(x)[0]
    fig, ax = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for i in range(n):
        ax[0, i].imshow(imgs[i]); ax[0, i].axis("off")
        r = ((rec[i].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        ax[1, i].imshow(r); ax[1, i].axis("off")
        ax[1, i].set_title(f"{psnr_t(rec[i:i+1], x[i:i+1]):.1f} dB", fontsize=8)
    ax[0, 0].set_title("Original", fontsize=9, loc="left"); ax[1, 0].set_title("Reconstruction", fontsize=9, loc="left")
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


def proposals_figure(restorer, imgs, masks, seeds=(0, 1, 2, 3), path=None):
    """Planche « abîmée / 4 propositions / original » pour chaque image."""
    n, cols = len(imgs), 2 + len(seeds)
    fig, ax = plt.subplots(n, cols, figsize=(2.1 * cols, 2.1 * n))
    ax = np.atleast_2d(ax)
    for r, (im, m) in enumerate(zip(imgs, masks)):
        damaged = im.copy(); damaged[m > 0] = 128
        outs = restorer.restore_batch(im, m, list(seeds))
        for c, (pic, title) in enumerate([(damaged, "abîmée")] + [(o, f"graine {s}") for o, s in zip(outs, seeds)]
                                         + [(im, "original")]):
            ax[r, c].imshow(pic); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(title, fontsize=9)
    fig.suptitle("Restauration générée (hypothèses plausibles, pas l'original)", fontsize=10)
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig
