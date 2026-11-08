"""Télécharge le jeu Moroccan Zellige (Kaggle) dans data/raw/."""
import os, shutil, kagglehub

SLUG = "anassiguedmi/moroccan-zellige"   # <- à remplacer
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")

def main():
    os.makedirs(DEST, exist_ok=True)
    chemin = kagglehub.dataset_download(SLUG)
    print("Téléchargé dans le cache :", chemin)
    for racine, _, fichiers in os.walk(chemin):
        for f in fichiers:
            rel = os.path.relpath(os.path.join(racine, f), chemin)
            cible = os.path.join(DEST, rel)
            os.makedirs(os.path.dirname(cible), exist_ok=True)
            shutil.copy2(os.path.join(racine, f), cible)
    print("Copié dans :", DEST)

if __name__ == "__main__":
    main()
