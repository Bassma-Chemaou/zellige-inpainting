"""Tableaux finaux de la méthode VQ-VAE + PixelCNN, à partir des CSV (sans GPU, sans torch).

Usage (depuis la racine du dépôt) :  python3 src/make_tables.py
"""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval_vqvae import METHODE, diversite_par_taille, tableau_ablation, team_comparison  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
T = "results/tables"

df = pd.read_csv(f"{T}/vqvae_pixelcnn.csv")
print(f"== {len(df)} lignes | {df.image.nunique()} images | {df.forme.nunique()} formes | "
      f"{df.masque_ratio.nunique()} surfaces de masque ==\n")

A, B = team_comparison(df, T)
A.to_csv(f"{T}/comparaison_methodes_A.csv", index=False)
B.to_csv(f"{T}/comparaison_methodes_B.csv", index=False)
print("== TABLEAU A : toutes les méthodes, masque 20 %, mêmes images ==")
print(A.round(3).to_string(), "\n")
print("== TABLEAU B : PSNR masqué / LPIPS masqué selon la taille du masque ==")
print(B.to_string(), "\n")
print("== Diversité LPIPS masquée de ta méthode, par taille de masque ==")
print(diversite_par_taille(df).to_string(), "\n")

# comparaison par cas (même image, même masque) : LPIPS masqué, graine principale
print("== Ta méthode vs chaque autre méthode : % de cas où ton LPIPS masqué est meilleur (même image, même masque) ==")
cle = ["image", "forme", "masque_ratio"]
for f in sorted(glob.glob(f"{T}/*.csv")):
    d = pd.read_csv(f)
    if not {"methode", "lpips_masque"}.issubset(d.columns) or not set(cle).issubset(d.columns):
        continue
    for m, g in d.groupby("methode"):
        if m == METHODE:
            continue
        j = df.merge(g, on=cle, suffixes=("", "_autre"))
        if len(j):
            print(f"  contre {m:12s}: {100 * (j.lpips_masque < j.lpips_masque_autre).mean():5.1f} %  ({len(j)} cas)")
print()

fichiers = sorted(glob.glob(f"{T}/ablation_vqvae_T*.csv"))
if fichiers:
    abl = {}
    for f in fichiers:
        t = re.search(r"T([0-9.]+)\.csv", f).group(1)
        abl["T = " + t.replace(".", ",")] = pd.read_csv(f)
    ab = tableau_ablation(abl)
    ab["N images"] = [d.image.nunique() for d in abl.values()]
    print("== ABLATION : température d'échantillonnage (masque 20 %) ==")
    print(ab.to_string(), "\n")
print("Fichiers écrits : comparaison_methodes_A.csv et comparaison_methodes_B.csv dans", T)
