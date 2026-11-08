"""Chargement des images 128x128 (cache .npy), augmentation, masques."""
import os
import numpy as np, pandas as pd, cv2, torch
from torch.utils.data import Dataset
from src.data.masks import make_mask, load_fixed_masks, KINDS, RATIOS

# Convention : images float32 dans [-1, 1], forme (3, H, W).
# Masque : (1, H, W), 1 = zone manquante.
# Val/test : le masque i correspond a la ligne i du CSV du split.

RAW, CACHE = "data/raw", "data/processed"


def build_cache(split, size=128):
    # Redimensionne les images du split, stockees en uint8 (N, H, W, 3) RGB
    df = pd.read_csv(f"data/splits/{split}.csv")
    arr = np.empty((len(df), size, size, 3), np.uint8)
    for i, f in enumerate(df.fichier):
        im = cv2.cvtColor(cv2.imread(os.path.join(RAW, f)), cv2.COLOR_BGR2RGB)
        arr[i] = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{split}_{size}.npy")
    np.save(path, arr)
    return path


def load_images(split, size=128):
    return np.load(os.path.join(CACHE, f"{split}_{size}.npy"))


def to_tensor(img_uint8):
    # (H, W, 3) uint8 -> (3, H, W) float32 dans [-1, 1]
    return torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 127.5 - 1.0


class InpaintTrain(Dataset):
    # Entrainement : masques tires a la volee + flips et rotations de 90 degres
    def __init__(self, size=128, ratios=(0.10, 0.20, 0.40), kinds=tuple(KINDS), seed=42):
        self.imgs, self.size = load_images("train", size), size
        self.ratios, self.kinds = list(ratios), list(kinds)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i]
        if self.rng.random() < 0.5: img = img[:, ::-1]
        if self.rng.random() < 0.5: img = img[::-1, :]
        img = np.rot90(img, int(self.rng.integers(0, 4)))
        ratio = self.ratios[int(self.rng.integers(len(self.ratios)))]
        kind = self.kinds[int(self.rng.integers(len(self.kinds)))]
        m = make_mask(self.size, self.size, ratio, kind, self.rng)
        return to_tensor(np.ascontiguousarray(img)), torch.from_numpy(m)[None].float()


class InpaintFixed(Dataset):
    # Val/test : images + masques fixes d'une forme et d'une surface donnees
    def __init__(self, split, kind, ratio, size=128):
        assert split in ("val", "test")
        self.imgs = load_images(split, size)
        self.masks = load_fixed_masks(split, size, size)[f"{kind}_{int(ratio * 100)}"]
        assert len(self.imgs) == len(self.masks)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return to_tensor(self.imgs[i]), torch.from_numpy(self.masks[i])[None].float()


def seed_worker(worker_id):
    # Chaque worker du DataLoader recoit son propre generateur aleatoire
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
