"""Evaluation commune : restore(img, mask, seed) -> uint8 (H, W, 3)."""
import time
import numpy as np, pandas as pd, torch
from tqdm import tqdm
import src.metrics as MT


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate_method(restore, methode, imgs, masks, files, seeds=(42,), vram_go=0.0, out_csv=None):
    # Une seule graine : methode deterministe. Plusieurs : best-of-N et diversite.
    rows = []
    for cle, arr in masks.items():
        forme, cible = cle.rsplit("_", 1)
        for k in tqdm(range(len(imgs)), desc=f"{methode} {cle}"):
            gt, m = imgs[k], arr[k]
            mb = m > 0
            props, dts = [], []
            for sd in seeds:
                _sync(); t0 = time.time()
                p = restore(gt, m, sd)
                _sync(); dts.append(time.time() - t0)
                props.append(p)
            assert all(np.array_equal(p[~mb], gt[~mb]) for p in props), "pixels connus modifies"
            p0, s0, l0 = MT.scores(props[0], gt)
            sm = [MT.scores_masked(p, gt, m) for p in props]
            row = dict(methode=methode, masque_ratio=int(cible) / 100, forme=forme, image=files[k],
                       psnr=p0, ssim=s0, lpips=l0, temps_s=dts[0], vram_go=vram_go, graine=seeds[0],
                       psnr_masque=sm[0][0], ssim_masque=sm[0][1], lpips_masque=sm[0][2],
                       taux_reel=float(m.mean()))
            if len(props) > 1:
                lm = [MT._lpips_map(props[i], props[j])
                      for i in range(len(props)) for j in range(i + 1, len(props))]
                row.update(best4_lpips_masque=min(v[2] for v in sm),
                           best4_psnr_masque=max(v[0] for v in sm),
                           div_lpips=float(np.mean([x.mean() for x in lm])),
                           div_lpips_masque=float(np.mean([x[mb].mean() for x in lm])))
            rows.append(row)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df
