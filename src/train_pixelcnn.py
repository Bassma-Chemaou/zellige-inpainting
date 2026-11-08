"""Entraînement du PixelCNN conditionné par le masque (notebook 05).

À chaque pas : image propre x, masque aléatoire m (formes et surfaces mélangées).
  cibles    = codes de x (VQ-VAE gelé)
  contexte  = codes de x*(1-m) (comme à l'inférence) + masque au niveau des codes
  perte     = entropie croisée sur les cases masquées uniquement.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .models.pixelcnn import PixelCNN, masked_ce
from .train_vqvae import set_seed
from .vq_data import InpaintDataset


def _batch_codes(vq, x, m):
    with torch.no_grad():
        clean = vq.encode_codes(x)
        dam = vq.encode_codes(x * (1 - m))
        mc = F.max_pool2d(m, vq.down)[:, 0] > 0
    return clean, dam, mc


@torch.no_grad()
def eval_pcnn(vq, pcnn, loader, device):
    pcnn.eval(); nll = acc = n = 0.0
    for x, m in loader:
        x, m = x.to(device), m.to(device)
        clean, dam, mc = _batch_codes(vq, x, m)
        logits = pcnn(clean, dam, mc)
        k = mc.float().sum().item()
        nll += masked_ce(logits, clean, mc).item() * k
        acc += ((logits.argmax(1) == clean) & mc).float().sum().item()
        n += k
    return nll / n, acc / n


def train_pixelcnn(vq, train_imgs, val_imgs, cfg, device, ckpt_dir, log=print):
    set_seed(cfg.get("seed", 42))
    os.makedirs(ckpt_dir, exist_ok=True)
    vq = vq.to(device).eval()
    for p in vq.parameters():
        p.requires_grad_(False)
    mcfg = dict(K=vq.K, ch=cfg["ch"], n_blocks=cfg["n_blocks"], k=cfg["kernel"],
                use_mask=cfg.get("use_mask", True))
    pcnn = PixelCNN(**mcfg).to(device)
    opt = torch.optim.Adam(pcnn.parameters(), lr=cfg["lr"])
    tl = DataLoader(InpaintDataset(train_imgs, fixed=False), batch_size=cfg["batch_size"],
                    shuffle=True, num_workers=cfg.get("num_workers", 2), drop_last=True)
    vl = DataLoader(InpaintDataset(val_imgs, fixed=True, seed=1000), batch_size=cfg["batch_size"])
    tag = cfg.get("tag", "pixelcnn")
    last, best = os.path.join(ckpt_dir, f"{tag}_last.pt"), os.path.join(ckpt_dir, f"{tag}_best.pt")
    hist, start, best_nll = [], 0, 1e9
    if os.path.exists(last):
        st = torch.load(last, map_location=device, weights_only=False)
        pcnn.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        hist, start, best_nll = st["hist"], st["epoch"], st["best_nll"]
        log(f"Reprise à l'époque {start}")
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None

    for ep in range(start, cfg["epochs"]):
        pcnn.train(); t0 = time.time(); tot = 0.0; nb = 0
        for x, m in tl:
            x, m = x.to(device), m.to(device)
            clean, dam, mc = _batch_codes(vq, x, m)
            loss = masked_ce(pcnn(clean, dam, mc), clean, mc)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(pcnn.parameters(), 1.0)
            opt.step(); tot += loss.item(); nb += 1
        v_nll, v_acc = eval_pcnn(vq, pcnn, vl, device)
        hist.append(dict(epoch=ep + 1, train_nll=tot / nb, val_nll=v_nll, val_acc=v_acc,
                         secondes=time.time() - t0))
        log(f"ép {ep+1:3d}/{cfg['epochs']} | NLL train {tot/nb:.3f} | NLL val {v_nll:.3f} | "
            f"précision val {v_acc*100:.1f}%")
        if v_nll < best_nll:
            best_nll = v_nll
            torch.save({"config": mcfg, "model": pcnn.state_dict()}, best)
        if (ep + 1) % cfg.get("save_every", 5) == 0 or ep + 1 == cfg["epochs"]:
            torch.save({"config": mcfg, "model": pcnn.state_dict(), "opt": opt.state_dict(),
                        "hist": hist, "epoch": ep + 1, "best_nll": best_nll}, last)

    if device.type == "cuda":
        log("VRAM max (Go) :", torch.cuda.max_memory_allocated() / 1e9)
    st = torch.load(best, map_location=device, weights_only=False)
    pcnn.load_state_dict(st["model"]); pcnn.eval()
    return pcnn, hist
