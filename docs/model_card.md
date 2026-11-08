# Fiche du modèle : GAN d'inpainting (U-Net + PatchGAN)

## Ce que fait le modèle
Complète une zone manquante d'une image 128 x 128 de zellige. Générateur U-Net (5 niveaux, entrée : image abîmée,
masque et canal de bruit, 16.66 M paramètres), discriminateur PatchGAN
(2.77 M). Les pixels connus sont toujours recollés sur la sortie.

## Variantes
- `gan_mix` : 150 époques, perte L1 (poids 100) + adverse. VRAM d'entraînement 1.92 Go.
- `gan_ms` : 150 époques (60 puis reprise), même perte + régularisation de diversité (adaptation d'une idée de la
  littérature, non reproduite à l'identique). VRAM d'entraînement 2.33 Go,
  meilleure époque 125.
- `gan_lam10` : ablation du poids λ (λ = 10, 30 époques, une seule graine, indicatif).
- Inférence : environ 0.89 Go de VRAM, quelques millisecondes par image.

## Données
Moroccan Zellige (Kaggle, DbCL v1.0), 1 500 images après nettoyage, découpage 70/15/15 par groupe de motifs
(voir `data/DATA_CARD.md`). Masques de validation et de test fixes (graines 1000 et 2000).

## Résultats sur le test (LPIPS zone masquée, masque 20 %, toutes formes confondues)
Moyenne : 0.590 | Telea : 0.582 | Navier-Stokes : 0.580
| gan_mix : 0.290 | gan_ms : 0.281

## Limites
- Le PSNR ne départage pas les méthodes et favorise la moyenne unie. Le GAN est meilleur en LPIPS et en SSIM,
  mais toutes les valeurs de SSIM restent basses : la géométrie du motif n'est pas reconstruite fidèlement.
- Les zones générées sont des textures plausibles, souvent granuleuses, avec des motifs incohérents.
- `gan_mix` ignore le canal de bruit (4 propositions quasi identiques). `gan_ms` varie surtout en texture fine.
- Résolution 128 x 128 uniquement ; jeu petit et peu varié ; checkpoint choisi sur la validation.
- Ablations non faites : résolution 256, modèle sans canal de bruit.

## Usages à éviter
Présenter une sortie comme l'original ; l'utiliser comme preuve ou dans une publication patrimoniale ou scientifique
sans mention explicite et validation par un spécialiste. Date : 2026-11-08.
