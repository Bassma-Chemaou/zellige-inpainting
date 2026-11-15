# LICENCES

| Element | Licence / conditions | Source |
|---|---|---|
| Jeu Moroccan Zellige (Kaggle) | Database Contents License (DbCL) v1.0 | https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige |
| Auteur du jeu | Anass Iguedmi | idem |
| Images individuelles | Origine non documentee (probablement web) ; usage academique uniquement, non redistribuees | voir data/DATA_CARD.md |
| LPIPS (poids AlexNet) | A verifier avant le rendu final | https://github.com/richzhang/PerceptualSimilarity |
| Bibliotheques (PyTorch, OpenCV, scikit-image, Gradio) | Licences open source | sites officiels |

Date de redaction : 2026-11-07
Texte de la DbCL : https://opendatacommons.org/licenses/dbcl/1-0/


## Modèles et bibliothèques utilisés par la méthode VQ-VAE + PixelCNN

Les modèles VQ-VAE et PixelCNN sont entraînés from scratch sur le jeu Moroccan Zellige (licence DbCL v1.0, voir plus haut) : aucun modèle génératif préentraîné n'est réutilisé. Le réseau AlexNet de la métrique LPIPS est préentraîné (poids fournis avec les paquets `lpips` et `torchvision`).

| Composant | Rôle | Licence (à vérifier sur la page du paquet avant le rendu) |
|---|---|---|
| PyTorch | modèles, entraînement | BSD-3 |
| NumPy, pandas, scikit-image | données, métriques | BSD-3 |
| OpenCV | images, masques, baseline | Apache-2.0 |
| lpips | métrique LPIPS | BSD-2 |
| Matplotlib | figures | licence Matplotlib (type PSF) |
| PyYAML | configurations | MIT |
| Gradio | démo | Apache-2.0 |
| kagglehub | téléchargement du jeu | Apache-2.0 |

Le code de la méthode (`src/models/vqvae.py`, `src/models/pixelcnn.py`, `src/train_vqvae.py`, `src/train_pixelcnn.py`, `src/eval_vqvae.py`) est écrit pour ce projet, d'après les publications citées dans le rapport (VQ-VAE : van den Oord et al., 2017 ; PixelCNN : van den Oord et al., 2016).
