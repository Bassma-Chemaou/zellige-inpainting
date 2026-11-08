# DATA_CARD : Jeu Zellige

## Source
- Jeu : Moroccan Zellige (Kaggle) : https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige
- Auteur du jeu : Anass Iguedmi
- Licence : Database Contents License (DbCL) v1.0
  https://opendatacommons.org/licenses/dbcl/1-0/
- Date de téléchargement : 2026-11-07
- Script : `data/download_zellige.py`

## Contenu
- 1 560 fichiers originaux (1 542 .jpg, 18 .jpeg), 37,5 Mo, tous en 256 x 256.
- Classes d'origine : `true` (mosaïques de zelliges géométriques) et `false`
  (carreaux décoratifs, motifs floraux ou peints). Les deux sont conservées.

## Nettoyage (graine 42)
1. Doublons exacts (md5) supprimés : 2.
2. Image quasi uniforme supprimée (netteté < 50) : 1.
3. Regroupement des motifs quasi identiques (distance de Hamming <= 4 sur
   empreinte dhash 64 bits) : chaque groupe reçoit un `source_id`.
4. Plafond de 3 images par groupe, puis de 1 500 images au total.
- Sélection finale : 1500 images, 1333 groupes
  (0 true, 0 false).

## Découpage 70 / 15 / 15 par `source_id` (aucune fuite entre splits)
- train : 1046 | val : 224 | test : 230
- Listes : `data/splits/train.csv`, `val.csv`, `test.csv`.

## Limites et précautions
- Les images originales proviennent probablement du web (certaines portent un
  filigrane de banque d'images). La licence DbCL couvre le contenu publié par
  l'auteur du jeu mais ne garantit pas les droits des sources d'origine.
- Usage strictement académique ; les images brutes ne sont pas redistribuées
  (dossier `data/raw/` ignoré par Git).
- Le jeu est petit et peu varié : les résultats ne se généralisent pas
  nécessairement à d'autres types de zelliges ou aux manuscrits.

## Masques (resolution 128 x 128)
- Formes : carre (position aleatoire), central, irregulier (traits epais).
- Surfaces cibles 10 / 20 / 40 % ; taux reels carre et central : 9,8 / 19,8 / 39,1 %
  (arrondi de la taille du cote) ; irregulier : 10,0 / 20,0 / 39,4 % en moyenne (tolerance +-5 % relatif).
- Masques val et test generes une fois (graines 1000 et 2000), fichiers data/masks/*.npz.
- Le masque i correspond a la ligne i de data/splits/val.csv ou test.csv.
