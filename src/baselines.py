"""Methodes sans apprentissage. Interface commune : restore(img, mask, seed)."""
import numpy as np, cv2


def restore_mean(img, mask, seed=0):
    # Remplit la zone manquante par la moyenne des pixels connus (plancher)
    m = np.asarray(mask) > 0
    out = img.copy()
    out[m] = img[~m].mean(axis=0).round().astype(np.uint8)
    return out


def _inpaint(img, mask, flag, radius=3):
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    out = cv2.inpaint(img, m, radius, flag)
    return np.where(m[..., None] > 0, out, img)   # pixels connus toujours conserves


def restore_telea(img, mask, seed=0):
    return _inpaint(img, mask, cv2.INPAINT_TELEA)


def restore_ns(img, mask, seed=0):
    return _inpaint(img, mask, cv2.INPAINT_NS)


METHODES = {"moyenne": restore_mean, "telea": restore_telea, "ns": restore_ns}
