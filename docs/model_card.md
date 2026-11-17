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


## VQ-VAE + PixelCNN (méthode de Malak)

### Ce que fait le modèle
Une image de zellige abîmée (128 × 128, zone masquée) est encodée en une grille de 32 × 32 codes visuels (VQ-VAE). Un PixelCNN tire les codes de la zone masquée un par un, en tenant compte du masque et du contexte connu. Le VQ-VAE décode ensuite la grille, et les pixels connus sont recollés sur le résultat. Quatre graines différentes donnent quatre propositions différentes : `restore(img, mask, seed)`.

### Architecture
| Élément | Détail |
|---|---|
| VQ-VAE | encodeur : 2 convolutions 4×4 de pas 2, une convolution 3×3 puis 2 blocs résiduels, projection 1×1 vers 64 dimensions ; décodeur symétrique (convolutions transposées, sortie Tanh) |
| Codebook | K = 512 codes de dimension 64, mise à jour par moyenne mobile (EMA, décroissance 0,99), initialisation sur des sorties de l'encodeur, réinitialisation des codes inutilisés (usage inférieur à 1 % de la moyenne) |
| PixelCNN | 12 blocs « gated » à convolutions masquées (type A en entrée, type B ensuite), 128 canaux ; un second flux non causal lit la grille de codes de l'image abîmée et le masque, et injecte ses features dans chaque bloc |
| Paramètres | VQ-VAE : 1 187 395 (dont 32 768 pour le codebook) ; PixelCNN : 5 638 080 |
| Échantillonnage | température 1,0, top-k = 20, ordre ligne par ligne, limité aux codes masqués |

### Données d'entraînement
Jeu Moroccan Zellige (Kaggle), 1 500 images retenues, découpage par groupe de motifs : 1 046 images d'entraînement, 224 de validation, 230 de test. Les masques d'entraînement sont tirés à la volée (carré, centré, irrégulier ; 10, 20 et 40 %) ; ceux de validation et de test sont les masques fixes de l'équipe.

### Entraînement
Adam, lr 2·10⁻⁴ (VQ-VAE, 500 époques) et 3·10⁻⁴ (PixelCNN, 100 époques), lot de 32, graine 42. Le VQ-VAE est entraîné sur des images complètes ; le PixelCNN avec masques aléatoires, l'entropie croisée étant calculée sur les codes masqués uniquement. Meilleur checkpoint choisi sur la validation (PSNR de reconstruction pour le VQ-VAE, NLL des codes masqués pour le PixelCNN). VRAM d'entraînement maximale : 0,40 Go (VQ-VAE) et 1,34 Go (PixelCNN).

### Résultats
**Qualité des composants.** Reconstruction du VQ-VAE sur la validation : 20,4 dB de PSNR (images complètes, sans masque) ; 100 % des codes utilisés, perplexité 403 sur 512. PixelCNN : NLL de validation 4,64 (4,11 à l'entraînement, léger surapprentissage), précision 12,3 % sur les codes masqués (0,2 % au hasard).

**Évaluation sur les 230 images de test × 9 masques × 4 graines (2 070 cas), masque de 20 %, LPIPS et PSNR calculés sur la zone masquée.**
| Méthode | LPIPS masqué (bas = mieux) | PSNR masqué | SSIM masqué | Best-of-4 (LPIPS masqué) | Diversité |
|---|---|---|---|---|---|
| Moyenne | 0,590 | 11,96 | 0,160 | - | - |
| Navier-Stokes | 0,580 | 11,65 | 0,188 | - | - |
| Telea | 0,582 | 11,64 | 0,189 | - | - |
| GAN | 0,290 | 11,35 | 0,236 | 0,289 | 0,001 |
| GAN + diversité | 0,281 | 11,19 | 0,234 | 0,268 | 0,040 |
| **VQ-VAE + PixelCNN** | **0,402 ± 0,006** | **9,10** | **0,124** | **0,345** | **0,275** |

**Effet de la taille du masque (LPIPS masqué).** VQ-VAE + PixelCNN : 0,309 (10 %), 0,402 (20 %), 0,456 (40 %) ; GAN : 0,221, 0,290, 0,354. L'écart avec le GAN reste d'environ 0,09 à 0,11 quelle que soit la taille. Diversité de la méthode : 0,205, 0,275, 0,331 : elle augmente avec la taille de la zone à compléter.

**Cas par cas** (même image, même masque, une proposition, LPIPS masqué) : la méthode fait mieux que Telea dans 84 % des cas, que Navier-Stokes dans 83 %, que la moyenne dans 93 %, mais mieux que le GAN dans seulement 17 % des cas.

**Coût.** Environ 768 ms par proposition (calculé en lot de 4, soit environ 3,1 s pour les 4), contre 5 à 6 ms pour le GAN. VRAM d'inférence : 0,10 Go mesuré isolément ; au plus 0,72 Go dans le notebook d'évaluation (d'autres éléments en mémoire). Limite du sujet : 12 Go.

**Ablation de la température** (100 premières images de test, masque 20 %, trois formes). La température 1,0 a été fixée avant l'ablation.
| Température | LPIPS masqué | Best-of-4 | Diversité |
|---|---|---|---|
| 0,8 | 0,447 | 0,390 | 0,295 |
| 1,0 | 0,415 | 0,361 | 0,280 |
| 1,2 | 0,393 | 0,350 | 0,262 |

Une température plus haute donne un meilleur LPIPS masqué et une diversité plus faible, ce qui est l'inverse de ce qu'on attendait pour la diversité ; nous ne l'avons pas expliqué. La température 1,2 n'a pas été adoptée afin de ne pas choisir un réglage sur le jeu de test.

Le PSNR favorise les images floues et le LPIPS les textures : aucune de ces mesures ne prouve que le motif est fidèle. Elles se lisent avec les planches d'exemples (`results/figures/`).

### Limites connues
- **Fidélité** : meilleure que les méthodes classiques en LPIPS, mais nettement moins bonne que le GAN (écart d'environ 0,10), et la plus faible de toutes les méthodes en PSNR et SSIM masqués (9,10 dB contre 11,2 à 12,0 pour les autres), y compris sous le simple remplissage par la moyenne. Causes probables, non testées : le tirage aléatoire des codes, et la reconstruction limitée du VQ-VAE (20,4 dB).
- **Best-of-4** : le meilleur des 4 est choisi en connaissant l'original, c'est donc une borne et non une mesure utilisable en pratique.
- **Diversité** : mesurée par une distance LPIPS entre propositions ; elle ne garantit pas que les variantes soient pertinentes ou plausibles pour un expert.
- La grille de codes fait 32 × 32 : chaque code couvre 4 × 4 pixels, donc la zone régénérée dépasse légèrement le masque et des coutures peuvent apparaître au bord (les pixels connus sont recollés tels quels).
- Échantillonnage séquentiel : environ 150 fois plus lent que le GAN.
- Une seule graine d'entraînement, jeu de 1 500 images peu varié, résolution 128 × 128 uniquement.
- Ablations réalisées : température. Non réalisées : taille du codebook (256 / 1 024), PixelCNN sans masque en entrée, résolution 256.

### Usages à éviter
Une restauration générée est une hypothèse plausible, pas une reconstitution historique. Ne pas la présenter comme l'original, ni l'utiliser comme preuve ou comme source patrimoniale sans validation par un spécialiste. Ne pas l'appliquer à des manuscrits religieux ou sensibles, ni à des documents contenant des données personnelles.
