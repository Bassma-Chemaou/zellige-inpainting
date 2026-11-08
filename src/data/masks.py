"""Masques d'inpainting : 1 = zone manquante, 0 = zone connue."""
import os
import numpy as np, cv2

KINDS  = ["square", "center", "irregular"]
RATIOS = [0.10, 0.20, 0.40]
SEEDS  = {"val": 1000, "test": 2000}   # graines fixes par split
TOL    = 0.05                           # tolérance relative sur le ratio (irrégulier)


def make_mask(h, w, ratio, kind, rng):
    m = np.zeros((h, w), np.uint8)
    s = int((ratio * h * w) ** 0.5)
    if kind == "square":
        y = int(rng.integers(0, h - s + 1)); x = int(rng.integers(0, w - s + 1))
        m[y:y + s, x:x + s] = 1
    elif kind == "center":
        y, x = (h - s) // 2, (w - s) // 2
        m[y:y + s, x:x + s] = 1
    else:  # irregular : traits épais, ratio final dans [ratio*(1-TOL), ratio*(1+TOL)]
        for _ in range(2000):
            if m.mean() >= ratio * (1 - TOL):
                break
            x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
            x2, y2 = x1 + int(rng.integers(-40, 41)), y1 + int(rng.integers(-40, 41))
            t = m.copy()
            cv2.line(t, (x1, y1), (x2, y2), 1, int(rng.integers(8, 24)))
            if t.mean() <= ratio * (1 + TOL):
                m = t
    return m


def build_fixed_masks(split, n_images, h=128, w=128, out_dir="data/masks"):
    """Génère et sauvegarde les masques fixes d'un split (val ou test)."""
    os.makedirs(out_dir, exist_ok=True)
    arrays = {}
    for ki, kind in enumerate(KINDS):
        for ri, ratio in enumerate(RATIOS):
            rng = np.random.default_rng(SEEDS[split] + 10 * ki + ri)
            arr = np.stack([make_mask(h, w, ratio, kind, rng) for _ in range(n_images)])
            arrays[f"{kind}_{int(ratio * 100)}"] = np.packbits(arr, axis=-1)
    path = os.path.join(out_dir, f"{split}_{h}.npz")
    np.savez_compressed(path, **arrays)
    return path


def load_fixed_masks(split, h=128, w=128, out_dir="data/masks"):
    """Renvoie un dict {'square_10': array (N, h, w) uint8, ...}."""
    z = np.load(os.path.join(out_dir, f"{split}_{h}.npz"))
    return {k: np.unpackbits(z[k], axis=-1)[..., :w] for k in z.files}
