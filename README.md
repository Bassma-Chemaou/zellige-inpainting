# Projet : restauration du patrimoine par inpainting

Compléter automatiquement la zone manquante d'une image de zellige marocain, et proposer **plusieurs complétions
cohérentes**. Trois familles de méthodes sont comparées sur les mêmes images, les mêmes masques fixes et les mêmes
graines : méthodes classiques (moyenne, Telea, Navier-Stokes), GAN d'inpainting (U-Net + PatchGAN) et
VQ-VAE + PixelCNN.

EMSI Rabat, filière IA & Data Science, 5e année, module « IA générative et vision » (Pr. Mohammed El Hassouni).
Réalisé par CHEMAOU EL FIHRI Bassma, YASSINE Chaymae et SABIR Malak (5IASD G3).

- Rapport final : [`report/Projet_GenIaVis_ChemaouElFihri_Bassma_Yassine_Chaymae_Sabir_Malak.pdf`](report/Projet_GenIaVis_ChemaouElFihri_Bassma_Yassine_Chaymae_Sabir_Malak.pdf) (source LaTeX : `report/rapport.tex`)
- Présentation de la soutenance : [`report/Presentation_Projet1_Inpainting_Zellige.pptx`](report/Presentation_Projet1_Inpainting_Zellige.pptx) (version PDF : [`report/Presentation_Projet1_Inpainting_Zellige.pdf`](report/Presentation_Projet1_Inpainting_Zellige.pdf))
- Vidéo de la démo : [`demo/demo.mp4`](demo/demo.mp4)

## Résultats principaux (230 images de test, masque de 20 %, mesures sur la zone masquée)

| Méthode | LPIPS masqué (bas = mieux) | PSNR masqué (dB) | SSIM masqué | Best-of-4 (LPIPS) | Diversité | Temps / proposition | VRAM d'inférence |
|---|---|---|---|---|---|---|---|
| Moyenne | 0,590 ± 0,008 | **11,96** | 0,160 | – | – | 1 ms (CPU) | – |
| Telea | 0,582 ± 0,010 | 11,64 | 0,189 | – | – | 3 ms (CPU) | – |
| Navier-Stokes | 0,580 ± 0,010 | 11,65 | 0,188 | – | – | 4 ms (CPU) | – |
| GAN | 0,290 ± 0,005 | 11,35 | **0,236** | 0,289 | 0,001 | 5 ms | 0,56 Go |
| GAN + diversité | **0,281 ± 0,005** | 11,19 | 0,234 | **0,268** | 0,040 | 6 ms | ≤ 0,89 Go |
| VQ-VAE + PixelCNN | 0,402 ± 0,006 | 9,10 | 0,124 | 0,345 | **0,275** | 768 ms (lot de 4) | ≤ 0,72 Go |

**Effet de la taille du masque** (PSNR masqué / LPIPS masqué) :

| Méthode | 10 % | 20 % | 40 % |
|---|---|---|---|
| Moyenne | 11,99 / 0,489 | 11,96 / 0,590 | 11,91 / 0,651 |
| Telea | 11,91 / 0,459 | 11,64 / 0,582 | 11,47 / 0,646 |
| Navier-Stokes | 11,93 / 0,460 | 11,65 / 0,580 | 11,48 / 0,639 |
| GAN | 11,64 / 0,221 | 11,35 / 0,290 | 11,11 / 0,354 |
| GAN + diversité | 11,45 / 0,217 | 11,19 / 0,281 | 10,93 / 0,353 |
| VQ-VAE + PixelCNN | 9,36 / 0,309 | 9,10 / 0,402 | 8,88 / 0,456 |

En bref : les GAN donnent les complétions perceptuellement les plus proches et les plus rapides, mais des propositions
presque identiques ; VQ-VAE + PixelCNN est la seule méthode dont les 4 propositions diffèrent nettement (diversité
environ 7 fois plus grande), au prix d'une fidélité moindre et d'un temps environ 150 fois plus long. Le PSNR favorise
le flou (la moyenne unie a le meilleur PSNR) : les chiffres se lisent toujours avec les exemples visuels de
`results/figures/`. Tableaux complets : `results/tables/comparaison_methodes_A.csv` et `comparaison_methodes_B.csv`.

## Installation

```bash
git clone https://github.com/Bassma-Chemaou/zellige-inpainting.git
cd zellige-inpainting
pip install -r requirements.txt
python data/download_zellige.py          # télécharge Moroccan Zellige (kagglehub) dans data/raw/
```

Tout s'exécute sur Google Colab ou Kaggle avec un GPU ; la VRAM maximale mesurée est de 2,33 Go (limite du sujet : 12 Go).

## Relancer les expériences

| Étape | Notebook | Code et paramètres |
|---|---|---|
| Données, nettoyage, découpage, masques | `notebooks/01_donnees_masques.ipynb` | `src/data/`, `data/splits/`, `data/masks/` |
| Méthodes classiques et métriques | `notebooks/02_baseline_telea_ns.ipynb` | `src/baselines.py`, `src/metrics.py`, `src/evaluate.py` |
| GAN d'inpainting | `notebooks/03_gan_inpainting.ipynb` | `src/models/unet_gan.py`, `src/train_gan.py`, `configs/gan*.yaml` |
| VQ-VAE | `notebooks/04_vqvae.ipynb` | `src/models/vqvae.py`, `src/train_vqvae.py`, `configs/vqvae.yaml` |
| PixelCNN et `restore` | `notebooks/05_pixelcnn_prior.ipynb` | `src/models/pixelcnn.py`, `src/train_pixelcnn.py`, `configs/pixelcnn.yaml` |
| Évaluation et ablations VQ-VAE + PixelCNN | `notebooks/06_evaluation_vqvae.ipynb` | `src/eval_vqvae.py` |
| Tout en un (Kaggle) | `notebooks/kaggle_pipeline_vqvae_pixelcnn.ipynb` | GPU, Internet activé, secret `GITHUB_TOKEN` |
| Tableaux finaux, sans GPU | – | `python src/make_tables.py` |

Tests rapides, sans GPU : `python tests/test_vq_pixelcnn.py` et `python tests/test_eval_vqvae.py`.

## Démo

```bash
python demo/app.py
```

Charger un zellige, peindre en rouge la zone à reconstruire, choisir la méthode (Telea, Navier-Stokes, GAN,
GAN + diversité, VQ-VAE + PixelCNN), puis cliquer sur « Proposer des complétions » : 4 propositions (graines 0 à 3),
avec le temps de calcul et, en option, la comparaison avec Telea. Chaque sortie porte la mention
« RESTAURATION GENEREE ». Vidéo de secours : `demo/demo.mp4`.

## Checkpoints et données lourdes (hors Git)

| Fichier | Taille | Emplacement attendu | Lien |
|---|---|---|---|
| `vqvae_best.pt`, `pixelcnn_best.pt` | 5 Mo, 40 Mo | `checkpoints/vqvae_K512/` | [Google Drive](https://drive.google.com/drive/folders/1Ik2mkZardI_Nmfv5VcwhnlCIMa3iZr5r?usp=sharing) |
| `best.pth` (GAN, GAN + diversité) | – | `checkpoints/gan_mix/`, `checkpoints/gan_ms/` | LIEN_CHECKPOINTS_GAN |

Les images brutes (`data/raw/`) ne sont pas redistribuées : elles se téléchargent avec `data/download_zellige.py`.

## Interfaces communes

- `src/data/masks.py : make_mask(h, w, ratio, kind, rng)` ; masques fixes de validation et de test dans `data/masks/`.
- `src/metrics.py : scores(pred, gt)` et `scores_masked(pred, gt, mask)`.
- `restore(img, mask, seed)` renvoie une image `uint8` de forme `(H, W, 3)`, pixels connus conservés ;
  `src/evaluate.py : evaluate_method(...)` produit le CSV de résultats.

```python
from src.models.pixelcnn import load_restorer
restore = load_restorer("checkpoints/vqvae_K512/vqvae_best.pt", "checkpoints/vqvae_K512/pixelcnn_best.pt").restore
out = restore(img, mask, seed=0)   # img uint8 (H, W, 3), mask : 1 = manquant
```

## Organisation du dépôt

```
README.md      présentation, installation, lancement, résultats
notebooks/     notebooks numérotés : données, baseline, GAN, VQ-VAE, PixelCNN, évaluation
src/           code réutilisable (données, modèles, entraînement, métriques, évaluation)
configs/       paramètres des expériences (YAML)
data/          script de téléchargement, fiche des données, licences, splits, masques fixes
results/       figures et tableaux générés
demo/          application Gradio et vidéo de secours
report/        rapport final (PDF et LaTeX) et présentation
docs/          licences, fiche du modèle, réflexion éthique
tests/         tests rapides sans GPU
```

## Données, licences et éthique

Jeu Moroccan Zellige (Kaggle, Anass Iguedmi, licence DbCL v1.0) : 1 500 images retenues après nettoyage, découpage
70 / 15 / 15 par groupe de motifs pour éviter toute fuite (`data/DATA_CARD.md`, `data/licences.csv`). Certaines
images portent un filigrane de banque d'images : usage strictement académique.

Une restauration générée est une **hypothèse plausible, pas une reconstitution historique**. Elle ne doit jamais être
présentée comme l'original ni servir de preuve ou de publication patrimoniale sans validation par un spécialiste.
Voir `docs/ethique.md`, `docs/model_card.md` et `docs/LICENCES.md`.
