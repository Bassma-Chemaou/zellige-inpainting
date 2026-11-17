"""Évaluation de VQ-VAE + PixelCNN avec l'évaluateur commun de l'équipe (src/evaluate.py).

- même fonction `evaluate_method`, mêmes images de test, mêmes masques fixes (data/masks/test_128.npz),
  mêmes graines pour toutes les méthodes -> CSV directement comparable à ceux du GAN et de la baseline ;
- les 4 propositions d'une image sont calculées en UN lot (beaucoup plus rapide) : le temps par
  proposition est donc un temps « en lot » (voir `temps_4props_s` pour le temps du lot entier).
"""
import os

import numpy as np
import pandas as pd

SEEDS = (0, 1, 2, 3)          # 4 propositions (graines 0 à 3, comme la démo)
METHODE = "VQ-VAE + PixelCNN"


# ----------------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------------
def load_restorer_from_dir(ckpt_dir, K=512, tag="pixelcnn", device=None, **kw):
    """Charge CKPT_DIR/vqvae_K{K}/vqvae_best.pt et CKPT_DIR/vqvae_K{K}/{tag}_best.pt."""
    import torch
    from .models.pixelcnn import PixelCNN, VQRestorer
    from .models.vqvae import VQVAE
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = os.path.join(ckpt_dir, f"vqvae_K{K}")
    a = torch.load(os.path.join(d, "vqvae_best.pt"), map_location=dev, weights_only=False)
    b = torch.load(os.path.join(d, f"{tag}_best.pt"), map_location=dev, weights_only=False)
    vq = VQVAE(**a["config"]); vq.load_state_dict(a["model"])
    pc = PixelCNN(**b["config"]); pc.load_state_dict(b["model"])
    return VQRestorer(vq, pc, dev, **kw)


def measure_inference_vram(restorer, img, mask, seeds=SEEDS):
    """VRAM max (Go) pour restaurer une image (modèles inclus). 0.0 sur CPU."""
    import torch
    if restorer.device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    restorer.restore_batch(img, mask, list(seeds))
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e9


# ----------------------------------------------------------------------------
# Évaluation
# ----------------------------------------------------------------------------
def cached_restore(restorer, seeds=SEEDS):
    """Renvoie (restore, temps) : restore(img, mask, seed) compatible avec evaluate_method,
    qui calcule toutes les propositions d'un cas en un seul lot. `temps` reçoit un temps par cas."""
    import time
    state, times = {"key": None, "outs": None}, []

    def _sync():
        if restorer.device.type == "cuda":
            import torch
            torch.cuda.synchronize()

    def restore(img, mask, seed):
        if seed not in seeds:
            return restorer.restore(img, mask, seed)
        key = (hash(img.tobytes()), hash(np.ascontiguousarray(mask).tobytes()))
        if state["key"] != key:
            _sync(); t0 = time.time()
            state["outs"] = restorer.restore_batch(img, mask, list(seeds))
            _sync(); times.append(time.time() - t0)
            state["key"] = key
        return state["outs"][list(seeds).index(seed)]

    return restore, times


def run_eval(restorer, imgs, masks, files, methode=METHODE, seeds=SEEDS, out_csv=None,
             n_images=None, vram_go=0.0, evaluate_fn=None):
    """Évalue sur imgs[:n] x tous les masques de `masks` ; écrit le CSV au format de l'équipe."""
    if evaluate_fn is None:
        from src.evaluate import evaluate_method as evaluate_fn
    n = n_images or len(imgs)
    masks = {k: v[:n] for k, v in masks.items()}
    restore, times = cached_restore(restorer, seeds)
    df = evaluate_fn(restore, methode, imgs[:n], masks, list(files[:n]), seeds=tuple(seeds),
                     vram_go=vram_go, out_csv=None)
    assert len(times) == len(df), (len(times), len(df))
    df["temps_4props_s"] = times                               # temps du lot de 4 propositions
    df["temps_s"] = np.array(times) / len(seeds)               # temps moyen par proposition (en lot)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


# ----------------------------------------------------------------------------
# Tableaux (mêmes colonnes que les tableaux A et B de l'équipe)
# ----------------------------------------------------------------------------
def _row(d, label, ratio):
    se = d["lpips_masque"].std() / np.sqrt(len(d))
    r = {"Méthode": label, "Masque": f"{int(round(ratio * 100))} %",
         "PSNR": d.psnr.mean(), "SSIM": d.ssim.mean(), "LPIPS": d.lpips.mean(),
         "PSNR masq.": d.psnr_masque.mean(), "SSIM masq.": d.ssim_masque.mean(),
         "LPIPS masq.": d.lpips_masque.mean(), "± ES": se}
    if "best4_lpips_masque" in d:
        r.update({"Best-of-4 (LPIPS masq.)": d.best4_lpips_masque.mean(),
                  "Diversité": d.div_lpips_masque.mean()})
    r.update({"Temps / prop. (ms)": 1000 * d.temps_s.mean(), "VRAM (Go)": d.vram_go.mean()})
    return r


def tableau_A(df, label=METHODE, ratio=0.2):
    """Une ligne du tableau A (toutes les formes de masque, surface `ratio`)."""
    d = df[np.isclose(df.masque_ratio, ratio)]
    return pd.DataFrame([_row(d, label, ratio)]).round(3)


def tableau_ablation(dfs, ratio=0.2):
    """dfs : {'K = 256': df, ...} -> tableau d'ablation (une ligne par réglage)."""
    return pd.concat([tableau_A(d, k, ratio) for k, d in dfs.items()], ignore_index=True).rename(
        columns={"Méthode": "Réglage"})


def tableau_B(df, label=METHODE):
    """Effet de la taille du masque : « PSNR masqué / LPIPS masqué » pour 10, 20, 40 %."""
    out = {"Méthode": label}
    for r in sorted(df.masque_ratio.unique()):
        d = df[np.isclose(df.masque_ratio, r)]
        out[f"{int(round(r * 100))} %"] = f"{d.psnr_masque.mean():.2f} / {d.lpips_masque.mean():.3f}"
    return pd.DataFrame([out])


def team_comparison(df, tables_dir="results/tables", ratio=0.2, own_label=METHODE):
    """Compare ta méthode aux CSV de l'équipe SUR LES MÊMES IMAGES que `df` (utile si tu as évalué un sous-ensemble).

    Lit tous les CSV du dossier (baseline, GAN...) qui ont les colonnes du format commun, ne garde que les images
    présentes dans `df`, puis retourne (tableau A au masque `ratio`, tableau B par taille de masque).
    """
    import glob
    need = {"methode", "masque_ratio", "forme", "image", "psnr", "ssim", "lpips",
            "psnr_masque", "ssim_masque", "lpips_masque", "temps_s", "vram_go"}
    images = set(df.image.unique())
    parts = {}
    for f in sorted(glob.glob(os.path.join(tables_dir, "*.csv"))):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        if not need.issubset(d.columns):
            continue
        d = d[d.image.isin(images)]
        for m, g in d.groupby("methode"):
            if m != own_label and len(g):
                parts.setdefault(m, []).append(g)
    methods = {m: pd.concat(gs, ignore_index=True) for m, gs in parts.items()}
    methods[own_label] = df
    A = pd.concat([tableau_A(d, m, ratio).assign(**{"N images": d.image.nunique()}) for m, d in methods.items()],
                  ignore_index=True)
    B = pd.concat([tableau_B(d, m) for m, d in methods.items()], ignore_index=True)
    return A, B


def diversite_par_taille(df):
    return df.groupby("masque_ratio")["div_lpips_masque"].mean().round(3)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_by_mask_size(dfs, path=None, metric="lpips_masque"):
    """Figure clé : qualité en fonction de la taille du masque (une courbe par méthode/réglage)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, d in dfs.items():
        g = d.groupby("masque_ratio")[metric]
        ax.errorbar([int(round(r * 100)) for r in g.mean().index], g.mean().values,
                    yerr=(g.std() / np.sqrt(g.count())).values, marker="o", capsize=3, label=name)
    ax.set_xlabel("surface masquée (%)"); ax.set_ylabel(metric.replace("_", " ") + "  (bas = mieux)" if "lpips" in metric else metric)
    ax.set_xticks([10, 20, 40]); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def best_worst_cases(df, files, masks, ratio=0.2, k=3):
    """3 meilleurs et 3 pires cas (LPIPS masqué, graine principale). Retourne [(idx_image, masque, forme, lpips)]."""
    d = df[np.isclose(df.masque_ratio, ratio)].sort_values("lpips_masque")
    pick = pd.concat([d.head(k), d.tail(k)])
    pos = {f: i for i, f in enumerate(files)}
    out = []
    for _, r in pick.iterrows():
        i = pos[r.image]
        out.append((i, masks[f"{r.forme}_{int(round(ratio * 100))}"][i], r.forme, float(r.lpips_masque)))
    return out
