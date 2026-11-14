"""Données pour VQ-VAE / PixelCNN.

Conventions du projet : images uint8 RGB 128x128, masque 1 = manquant.
`load_images` accepte un dossier, un CSV de split (data/splits/*.csv) ou un
fichier .npy/.npz déjà prétraité. Adapte COL_CANDIDATES / ROOTS à la structure
exacte du dépôt de l'équipe si besoin.
"""
import os
from pathlib import Path

import numpy as np

try:  # masques de l'équipe (src/data/masks.py)
    from src.data.masks import make_mask
except Exception:  # repli : même fonction que dans le sujet
    import cv2

    def make_mask(h, w, ratio, kind, rng):
        m = np.zeros((h, w), np.uint8)
        s = int((ratio * h * w) ** 0.5)
        if kind == "square":
            y = int(rng.integers(0, h - s + 1)); x = int(rng.integers(0, w - s + 1))
            m[y:y + s, x:x + s] = 1
        elif kind == "center":
            y, x = (h - s) // 2, (w - s) // 2
            m[y:y + s, x:x + s] = 1
        else:  # irrégulier : traits épais jusqu'au ratio
            while m.mean() < ratio:
                x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
                x2, y2 = x1 + int(rng.integers(-40, 41)), y1 + int(rng.integers(-40, 41))
                cv2.line(m, (x1, y1), (x2, y2), 1, int(rng.integers(8, 24)))
        return m

COL_CANDIDATES = ["path", "filepath", "file", "fichier", "filename", "image", "img"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _read(path, size):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if im.shape[:2] != (size, size):
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return im


def load_images(source, size=128, root=None):
    """Retourne un tableau uint8 (N, size, size, 3) RGB."""
    source = Path(source)
    if source.suffix in (".npy", ".npz"):
        a = np.load(source)
        a = a[a.files[0]] if source.suffix == ".npz" else a
        return a.astype(np.uint8)
    if source.is_dir():
        files = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMG_EXT)
        return np.stack([_read(p, size) for p in files])
    import pandas as pd
    df = pd.read_csv(source)
    col = next((c for c in COL_CANDIDATES if c in df.columns), df.columns[0])
    roots = [Path(root)] if root else [source.parent, source.parent.parent, source.parent.parent / "raw",
                                        source.parent.parent / "processed", Path(".")]
    out = []
    for name in df[col]:
        p = Path(name)
        cand = [p] + [r / p for r in roots] + [r / p.name for r in roots]
        hit = next((c for c in cand if c.exists()), None)
        if hit is None:
            raise FileNotFoundError(f"{name} introuvable (essayé : {[str(c) for c in cand[:4]]}...)")
        out.append(_read(hit, size))
    return np.stack(out)


def augment(img, rng):
    """Retournements + rotations de 90° (adaptés aux zelliges)."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1]
    return np.ascontiguousarray(np.rot90(img, int(rng.integers(0, 4))))


class InpaintDataset:
    """Renvoie (image float [-1,1] (3,H,W), masque float (1,H,W)).

    fixed=True  : masques déterministes (validation) -> un par image, graine fixe.
    fixed=False : masques tirés à la volée (entraînement) + augmentations.
    """

    def __init__(self, imgs, ratios=(0.1, 0.2, 0.4), kinds=("square", "center", "irregular"),
                 fixed=False, seed=0, aug=True):
        self.imgs, self.ratios, self.kinds = imgs, ratios, kinds
        self.fixed, self.seed, self.aug = fixed, seed, aug and not fixed

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        import torch
        rng = np.random.default_rng(self.seed + i if self.fixed else None)
        im = self.imgs[i]
        if self.aug:
            im = augment(im, rng)
        h, w = im.shape[:2]
        ratio = self.ratios[int(rng.integers(len(self.ratios)))]
        kind = self.kinds[int(rng.integers(len(self.kinds)))]
        m = make_mask(h, w, ratio, kind, rng).astype(np.float32)
        x = torch.from_numpy(im.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
        return x, torch.from_numpy(m)[None]


class ImageDataset:
    """Images seules (entraînement du VQ-VAE) avec augmentations optionnelles."""

    def __init__(self, imgs, aug=True, seed=0):
        self.imgs, self.aug, self.rng = imgs, aug, np.random.default_rng(seed)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        import torch
        im = augment(self.imgs[i], np.random.default_rng()) if self.aug else self.imgs[i]
        return (torch.from_numpy(im.astype(np.float32) / 127.5 - 1).permute(2, 0, 1),)


def _find_in_kaggle_input(first, base="/kaggle/input"):
    """Cherche dans /kaggle/input le dossier racine tel que racine/first existe (jeu ajouté en « Input »)."""
    if not os.path.isdir(base):
        return None
    first_n = first.replace("\\", "/")
    for dirpath, _, files in os.walk(base):
        if os.path.basename(first_n) in files:
            full = os.path.join(dirpath, os.path.basename(first_n)).replace("\\", "/")
            if full.endswith(first_n):
                return full[: -len(first_n)]
    return None


def ensure_data(backup_dir=None, size=128, splits=("train", "val", "test")):
    """Prépare les images EXACTEMENT comme l'équipe (src/data/datasets.py : RGB, INTER_AREA, cache .npy).

    1. restaure data/processed/*.npy depuis une sauvegarde (Drive) si elle existe ;
    2. sinon télécharge le jeu Kaggle (data/download_zellige.py) et construit le cache ;
    3. sauvegarde le cache sur Drive pour les prochaines sessions Colab.
    Retourne un tableau uint8 (N, size, size, 3) par split, dans l'ordre des CSV (= ordre des masques fixes).
    """
    import shutil
    import subprocess

    import pandas as pd
    from src.data import datasets as D

    os.makedirs(D.CACHE, exist_ok=True)
    name = lambda sp: f"{sp}_{size}.npy"
    for sp in splits:                                           # 1) restauration depuis Drive
        dst = os.path.join(D.CACHE, name(sp))
        src = os.path.join(backup_dir, "processed", name(sp)) if backup_dir else None
        if not os.path.exists(dst) and src and os.path.exists(src):
            shutil.copy(src, dst); print("Cache restauré depuis la sauvegarde :", name(sp))
    missing = [sp for sp in splits if not os.path.exists(os.path.join(D.CACHE, name(sp)))]
    if missing:                                                 # 2) téléchargement + cache
        first = pd.read_csv(f"data/splits/{missing[0]}.csv").fichier.iloc[0]
        if not os.path.exists(os.path.join(D.RAW, first)):
            root = _find_in_kaggle_input(first)             # jeu déjà attaché au notebook Kaggle ?
            if root:
                print("Jeu trouvé dans les données d'entrée Kaggle :", root)
                D.RAW = root                                 # build_cache lira directement depuis là
        if not os.path.exists(os.path.join(D.RAW, first)):
            print("Téléchargement du jeu Kaggle (data/download_zellige.py)...")
            r = subprocess.run(["python", "data/download_zellige.py"], capture_output=True, text=True)
            print((r.stdout + r.stderr)[-1500:])
            if not os.path.exists(os.path.join(D.RAW, first)):
                raise FileNotFoundError(
                    f"{first} introuvable dans {D.RAW} : le téléchargement Kaggle a échoué "
                    "(voir le message ci-dessus). Alternative : copier data/processed/*.npy depuis un coéquipier.")
        for sp in missing:
            print("Construction du cache :", D.build_cache(sp, size))
    if backup_dir:                                              # 3) sauvegarde sur Drive
        os.makedirs(os.path.join(backup_dir, "processed"), exist_ok=True)
        for sp in splits:
            shutil.copy(os.path.join(D.CACHE, name(sp)), os.path.join(backup_dir, "processed", name(sp)))
    return tuple(D.load_images(sp, size) for sp in splits)
