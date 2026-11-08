"""Entraînement du VQ-VAE (notebook 04).

- entraîné sur des images COMPLÈTES (non masquées) ;
- suivi de l'utilisation du codebook (% de codes utilisés, perplexité) ;
- réinitialisation des codes morts (EMA) ;
- meilleur checkpoint choisi sur la reconstruction de validation ;
- checkpoint de reprise toutes les `save_every` époques (sessions Colab coupées).
"""
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .models.vqvae import VQVAE, codebook_usage
from .vq_data import ImageDataset


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def psnr_t(a, b):
    """PSNR entre tenseurs dans [-1,1] (échelle 0-255)."""
    mse = F.mse_loss((a + 1) * 127.5, (b + 1) * 127.5).item()
    return 10 * np.log10(255 ** 2 / max(mse, 1e-10))


@torch.no_grad()
def evaluate_recon(model, loader, device):
    model.eval()
    ps, n = 0.0, 0
    for (x,) in loader:
        x = x.to(device)
        rec, _, _ = model(x)
        ps += psnr_t(rec, x) * len(x); n += len(x)
    return ps / n


def train_vqvae(train_imgs, val_imgs, cfg, device, ckpt_dir, log=print):
    """cfg : dict (voir configs/vqvae.yaml). Retourne (modèle, historique)."""
    set_seed(cfg.get("seed", 42))
    os.makedirs(ckpt_dir, exist_ok=True)
    mcfg = dict(K=cfg["K"], D=cfg["D"], hidden=cfg["hidden"], n_res=cfg["n_res"],
                beta=cfg["beta"], ema=cfg["ema"])
    model = VQVAE(**mcfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    tl = DataLoader(ImageDataset(train_imgs, aug=True), batch_size=cfg["batch_size"], shuffle=True,
                    num_workers=cfg.get("num_workers", 2), drop_last=True)
    vl = DataLoader(ImageDataset(val_imgs, aug=False), batch_size=cfg["batch_size"])
    rec_loss = F.l1_loss if cfg.get("recon", "l1") == "l1" else F.mse_loss

    last, best = os.path.join(ckpt_dir, "vqvae_last.pt"), os.path.join(ckpt_dir, "vqvae_best.pt")
    hist, start, best_psnr = [], 0, -1.0
    if os.path.exists(last):  # reprise
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        hist, start, best_psnr = st["hist"], st["epoch"], st["best_psnr"]
        log(f"Reprise à l'époque {start}")

    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    step, reset_every = 0, cfg.get("reset_every", 100)
    for ep in range(start, cfg["epochs"]):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0; n_reset = 0
        for (x,) in tl:
            x = x.to(device)
            if step == 0 and start == 0:  # init du codebook sur les sorties de l'encodeur
                with torch.no_grad():
                    model.vq.init_from_batch(model.encoder(x))
            rec, vq_loss, idx = model(x)
            loss = rec_loss(rec, x) + vq_loss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1; step += 1
            if cfg["ema"] and ep < cfg.get("reset_until", 30) and step % reset_every == 0:
                with torch.no_grad():
                    n_reset += model.vq.reset_dead_codes(model.encoder(x))
        val_psnr = evaluate_recon(model, vl, device)
        used, perp, _ = codebook_usage(model, vl, device)
        row = dict(epoch=ep + 1, loss=tot / nb, val_psnr=val_psnr, codes_utilises_pct=used,
                   perplexite=perp, codes_reinit=n_reset, secondes=time.time() - t0)
        hist.append(row)
        log(f"ép {ep+1:3d}/{cfg['epochs']} | perte {row['loss']:.4f} | PSNR val {val_psnr:.2f} dB | "
            f"codes {used:.0f}% | perplexité {perp:.0f} | reset {n_reset}")
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({"config": mcfg, "model": model.state_dict()}, best)
        if (ep + 1) % cfg.get("save_every", 5) == 0 or ep + 1 == cfg["epochs"]:
            torch.save({"config": mcfg, "model": model.state_dict(), "opt": opt.state_dict(),
                        "hist": hist, "epoch": ep + 1, "best_psnr": best_psnr}, last)

    if device.type == "cuda":
        log("VRAM max (Go) :", torch.cuda.max_memory_allocated() / 1e9)
    st = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(st["model"]); model.eval()
    return model, hist


def save_history(hist, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader(); w.writerows(hist)


@torch.no_grad()
def encode_dataset(model, imgs, device, bs=64):
    """Encode tout le jeu -> tableau d'entiers (N,h,w) à sauvegarder en .npy (hors Git)."""
    model.eval(); out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[i:i + bs].astype(np.float32) / 127.5 - 1).permute(0, 3, 1, 2).to(device)
        out.append(model.encode_codes(x).cpu().numpy().astype(np.int16))
    return np.concatenate(out)
