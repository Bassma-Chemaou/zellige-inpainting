# Éthique

- Une restauration générée est une **hypothèse plausible**, pas une reconstitution historique. Elle ne doit jamais être
  présentée comme l'original, ni servir de preuve ou de source pour une publication patrimoniale ou scientifique sans
  mention explicite et validation par un spécialiste.
- Toute sortie de la démo porte la mention « restauration générée ».
- Provenance des données : le jeu Kaggle (DbCL v1.0) compile des images dont l'origine individuelle n'est pas
  documentée ; certaines portent le filigrane d'une banque d'images. Usage académique uniquement, images brutes non
  redistribuées (`data/raw/` hors de Git).
- Aucun manuscrit, texte religieux ou document à données personnelles n'est utilisé dans ce travail.
- Le modèle peut inventer des motifs faux ou « lisser » des particularités locales : à signaler dans tout usage.
Date : 2026-11-08.


## Spécificités de VQ-VAE + PixelCNN

- **Les propositions sont des tirages aléatoires.** Contrairement à une méthode déterministe, la méthode tire les codes manquants au hasard : deux graines donnent deux restaurations différentes, toutes plausibles, aucune « vraie ». Présenter une seule proposition comme « la » restauration serait trompeur ; la démo en affiche quatre pour cette raison.
- **Elle peut inventer un motif crédible mais faux** (symétrie, rosace, couleur). Une restauration réaliste n'est pas une restauration exacte : dans nos mesures, la fidélité en pixels (PSNR, SSIM) de cette méthode est la plus faible de toutes celles comparées.
- **Toute sortie porte la mention « restauration générée »** (démo et figures) et ne doit pas être détachée de cette mention.
- **Usage patrimonial** : aucune restauration générée ne doit servir de preuve, de publication scientifique ou patrimoniale, ni de base à une restauration physique sans validation explicite par un spécialiste.
- **Manuscrits** : la méthode n'a pas été entraînée ni évaluée sur des manuscrits. Éviter les textes religieux ou sensibles sans autorisation et les documents contenant des données personnelles ; un manuscrit « complété » pourrait inventer du texte.
- **Biais du jeu de données** : 1 500 images de zelliges, peu variées, dont certaines avec filigrane de banque d'images ; la méthode peut mal fonctionner sur des styles, régions ou états de conservation absents du jeu.
