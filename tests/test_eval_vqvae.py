"""Teste le branchement sur evaluate_method SANS GPU (évaluateur factice) : python tests/test_eval_vqvae.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval_vqvae import (best_worst_cases, cached_restore, run_eval, tableau_A, tableau_B,  # noqa: E402
                            tableau_ablation, diversite_par_taille)
from src.models.pixelcnn import PixelCNN, VQRestorer  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def fake_evaluate(restore, methode, imgs, masks, files, seeds=(42,), vram_go=0.0, out_csv=None):
    """Même signature et même boucle que src/evaluate.evaluate_method, métriques factices."""
    rows = []
    for cle, arr in masks.items():
        forme, cible = cle.rsplit("_", 1)
        for k in range(len(imgs)):
            gt, m = imgs[k], arr[k]
            props = [restore(gt, m, sd) for sd in seeds]
            assert all(np.array_equal(p[~(m > 0)], gt[~(m > 0)]) for p in props)
            diffs = [np.abs(props[0].astype(float) - p).mean() for p in props[1:]]
            row = dict(methode=methode, masque_ratio=int(cible) / 100, forme=forme, image=files[k],
                       psnr=20., ssim=.8, lpips=.2, temps_s=0., vram_go=vram_go, graine=seeds[0],
                       psnr_masque=11., ssim_masque=.2, lpips_masque=float(m.mean()), taux_reel=float(m.mean()))
            if len(props) > 1:
                row.update(best4_lpips_masque=0.1, best4_psnr_masque=12., div_lpips=0.01,
                           div_lpips_masque=float(np.mean(diffs)))
            rows.append(row)
    return pd.DataFrame(rows)


def test_run_eval_and_tables():
    torch.manual_seed(0)
    vq = VQVAE(K=32, D=16, hidden=32, n_res=1).eval(); pc = PixelCNN(K=32, ch=32, n_blocks=2).eval()
    r = VQRestorer(vq, pc, device="cpu", top_k=8)
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (3, 128, 128, 3), dtype=np.uint8)
    masks = {}
    for kind in ("square", "center"):
        for pct in (10, 20):
            a = np.zeros((3, 128, 128), np.uint8); s = int((pct / 100 * 128 * 128) ** .5)
            a[:, 30:30 + s, 30:30 + s] = 1; masks[f"{kind}_{pct}"] = a
    files = [f"img_{i}.jpg" for i in range(3)]
    df = run_eval(r, imgs, masks, files, evaluate_fn=fake_evaluate, vram_go=0.5)
    assert len(df) == 3 * 4 and (df.temps_s > 0).all()
    assert np.allclose(df.temps_4props_s, df.temps_s * 4)
    assert (df.div_lpips_masque > 0).all(), "les 4 propositions doivent différer"
    A = tableau_A(df, ratio=0.2); B = tableau_B(df)
    assert "Diversité" in A.columns and "10 %" in B.columns and "20 %" in B.columns
    assert len(tableau_ablation({"T = 0,8": df, "T = 1,0": df})) == 2
    assert len(diversite_par_taille(df)) == 2
    assert len(best_worst_cases(df, files, masks, ratio=0.2, k=1)) == 2


def test_team_comparison_uses_same_images_only(tmp_path=None):
    import tempfile
    from src.eval_vqvae import team_comparison
    d = tempfile.mkdtemp()
    rows = []
    for k in range(10):                              # CSV d'équipe : 10 images
        for forme in ("square", "center"):
            for r in (0.1, 0.2):
                rows.append(dict(methode="Telea", masque_ratio=r, forme=forme, image=f"img_{k}.jpg", psnr=20., ssim=.8,
                                 lpips=.2, temps_s=.001, vram_go=0., psnr_masque=11., ssim_masque=.2,
                                 lpips_masque=0.58 if k < 4 else 9.0))     # les images 4..9 ne doivent pas compter
    pd.DataFrame(rows).to_csv(d + "/baseline.csv", index=False)
    mine = pd.DataFrame([dict(methode="VQ-VAE + PixelCNN", masque_ratio=r, forme=f, image=f"img_{k}.jpg", psnr=18., ssim=.8,
                              lpips=.2, temps_s=.7, vram_go=.5, psnr_masque=10.8, ssim_masque=.15, lpips_masque=.46,
                              best4_lpips_masque=.41, div_lpips_masque=.3)
                         for k in range(4) for f in ("square", "center") for r in (0.1, 0.2)])
    A, B = team_comparison(mine, tables_dir=d)
    tel = A[A["Méthode"] == "Telea"].iloc[0]
    assert abs(tel["LPIPS masq."] - 0.58) < 1e-6 and tel["N images"] == 4
    assert list(A["Méthode"]) == ["Telea", "VQ-VAE + PixelCNN"] and len(B) == 2


def test_cached_restore_batches_once():
    torch.manual_seed(0)
    vq = VQVAE(K=32, D=16, hidden=32, n_res=1).eval(); pc = PixelCNN(K=32, ch=32, n_blocks=2).eval()
    r = VQRestorer(vq, pc, device="cpu", top_k=8)
    calls = []
    orig = r.restore_batch
    r.restore_batch = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    restore, times = cached_restore(r)
    img = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    m = np.zeros((128, 128), np.uint8); m[40:70, 40:70] = 1
    outs = [restore(img, m, s) for s in (0, 1, 2, 3)]
    assert len(calls) == 1 and len(times) == 1
    assert (outs[0] != outs[1]).any()
    assert (outs[2] == r.restore(img, m, 2)).all() or np.abs(outs[2].astype(int) - r.restore(img, m, 2)).max() <= 2


if __name__ == "__main__":
    test_run_eval_and_tables(); print("OK  test_run_eval_and_tables")
    test_cached_restore_batches_once(); print("OK  test_cached_restore_batches_once")
    test_team_comparison_uses_same_images_only(); print("OK  test_team_comparison_uses_same_images_only")
