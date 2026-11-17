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


## Méthode VQ-VAE + PixelCNN

Complétion de la zone manquante en deux temps : un VQ-VAE encode l'image en grille de 32 × 32 codes, un PixelCNN conditionné par le masque tire les codes manquants (4 propositions par graines différentes).

| Étape | Notebook / fichier |
|---|---|
| VQ-VAE | `notebooks/04_vqvae.ipynb`, `src/models/vqvae.py`, `configs/vqvae.yaml` |
| PixelCNN + `restore(img, mask, seed)` | `notebooks/05_pixelcnn_prior.ipynb`, `src/models/pixelcnn.py`, `configs/pixelcnn.yaml` |
| Évaluation et ablations | `notebooks/06_evaluation_vqvae.ipynb`, `src/eval_vqvae.py`, `results/tables/vqvae_pixelcnn.csv` |
| Tout en un (Kaggle) | `notebooks/kaggle_pipeline_vqvae_pixelcnn.ipynb` |
| Tableaux finaux (sans GPU) | `python3 src/make_tables.py` |

**Relancer** : exécuter le notebook tout-en-un sur Kaggle (GPU, Internet activé, secret `GITHUB_TOKEN`). Tests rapides sans GPU : `python tests/test_vq_pixelcnn.py` et `python tests/test_eval_vqvae.py`.

**Checkpoints** (hors Git, `vqvae_best.pt` 5 Mo et `pixelcnn_best.pt` 40 Mo) : https://drive.google.com/drive/folders/1Ik2mkZardI_Nmfv5VcwhnlCIMa3iZr5r?usp=sharing. À placer dans `checkpoints/vqvae_K512/`.

**Résultats** (230 images de test × 9 masques × 4 graines ; masque 20 %, zone masquée) : LPIPS 0,402 (GAN : 0,290 ; Telea : 0,582), diversité 0,275 (GAN + diversité : 0,040), best-of-4 0,345, mais PSNR masqué 9,10 dB (Telea : 11,64). Environ 768 ms par proposition (lot de 4) contre 5 à 6 ms pour le GAN. VRAM d'inférence : 0,10 Go isolée, au plus 0,72 Go dans l'évaluation ; entraînement : 0,40 Go (VQ-VAE) et 1,34 Go (PixelCNN). Détails et limites : `docs/model_card.md`.

**Interface commune** :
```python
from src.models.pixelcnn import load_restorer
restore = load_restorer("checkpoints/vqvae_K512/vqvae_best.pt", "checkpoints/vqvae_K512/pixelcnn_best.pt").restore
out = restore(img, mask, seed=0)   # img uint8 (H, W, 3), mask 1 = manquant
```
