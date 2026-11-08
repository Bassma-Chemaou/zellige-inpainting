# Projet 1 : restauration du patrimoine par inpainting

Zelliges abîmés artificiellement, complétés par trois familles de méthodes : baseline (moyenne, Telea, Navier-Stokes),
GAN (U-Net + PatchGAN) et VQ-VAE + PixelCNN (équipe). Mêmes images, mêmes masques fixes et mêmes graines pour tous.

## Lancer
1. `pip install -r requirements.txt`
2. `python data/download_zellige.py` puis les notebooks dans l'ordre `notebooks/01` à `07`.
3. Démo : `python demo/app.py` (checkpoints requis, lien de téléchargement ci-dessous).

## Interfaces communes
- `src/data/masks.py : make_mask(h, w, ratio, kind, rng)` ; masques fixes dans `data/masks/`.
- `src/metrics.py : scores(pred, gt)` et `scores_masked(pred, gt, mask)`.
- `restore(img, mask, seed)` -> uint8 (H, W, 3) ; `src/evaluate.py : evaluate_method(...)` produit le CSV de résultats.

## Résultats (test, masque 20 %)
methode   PSNR  SSIM  LPIPS  PSNR_masque  SSIM_masque  LPIPS_masque  LPIPS_masque_sem  Best_of_4_LPIPS_masque  Diversite  Temps_s  VRAM_Go
moyenne 18.974 0.804  0.224       11.962        0.160         0.590             0.008                     NaN        NaN    0.001    0.000
  telea 18.652 0.817  0.218       11.640        0.189         0.582             0.010                     NaN        NaN    0.003    0.000
     ns 18.666 0.817  0.216       11.654        0.188         0.580             0.010                     NaN        NaN    0.004    0.000
    gan 18.358 0.826  0.106       11.346        0.236         0.290             0.005                   0.288      0.001    0.005    0.564
 gan_ms 18.206 0.826  0.104       11.194        0.234         0.281             0.005                   0.268      0.040    0.006    0.891

Détails : `results/tables/`, figures : `results/figures/`. Fiche modèle et éthique : `docs/`.

## Checkpoints et données lourdes
Lien à compléter (Drive ou Hugging Face Hub) : ...
