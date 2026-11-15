"""Demo Gradio : charger une image, peindre la zone a reconstruire, obtenir des propositions."""
import os, sys, time
import numpy as np, cv2
import gradio as gr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import src.baselines as B
import src.models.unet_gan as U
from src.models.pixelcnn import make_restore as make_vq_restore

SIZE = 128
CKPTS = {"GAN (sans diversité)": "checkpoints/gan_mix/best.pth",
         "GAN + diversité": "checkpoints/gan_ms/best.pth"}
CLASSIQUES = {"Telea": B.restore_telea, "Navier-Stokes": B.restore_ns}
VQ_NAME = "VQ-VAE + PixelCNN"
VQ_CKPT = ("checkpoints/vqvae_K512/vqvae_best.pt", "checkpoints/vqvae_K512/pixelcnn_best.pt")
# Pour ajouter VQ-VAE + PixelCNN : une entree de plus ici, avec une fonction restore(img, mask, seed)
_cache = {}


def get_restore(name):
    if name in CLASSIQUES:
        return CLASSIQUES[name]
    if name == VQ_NAME:
        if name not in _cache:
            _cache[name] = make_vq_restore(*VQ_CKPT)
        return _cache[name]
    if name not in _cache:
        _cache[name] = U.make_restore(CKPTS[name])
    return _cache[name]


def _prepare(editor_value):
    if not editor_value or editor_value.get("background") is None:
        raise gr.Error("Charge d'abord une image.")
    img = np.asarray(editor_value["background"])
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = np.ascontiguousarray(img[..., :3]).astype(np.uint8)
    h, w = img.shape[:2]
    mask = np.zeros((h, w), bool)
    for layer in editor_value.get("layers") or []:
        if layer is None:
            continue
        layer = np.asarray(layer)
        if layer.ndim == 3:
            a = layer[..., 3] if layer.shape[-1] == 4 else layer.max(-1)
        else:
            a = layer
        if a.shape != (h, w):
            a = cv2.resize(a.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        mask |= (a > 0)
    if not mask.any():
        raise gr.Error("Peins d'abord, avec le pinceau, la zone à reconstruire.")
    return img, mask


def _marquer(img):
    out = img.copy()
    h, w = out.shape[:2]
    s = max(0.4, w / 700)
    t = max(1, int(round(s * 1.5)))
    txt, pos = "RESTAURATION GENEREE", (6, h - 8)
    cv2.putText(out, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), t + 2, cv2.LINE_AA)
    cv2.putText(out, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), t, cv2.LINE_AA)
    return out


def _restaurer(fn, img, mask, seed):
    h, w = img.shape[:2]
    small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    ms = (cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    out = fn(small, ms, seed)
    up = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    res = img.copy()
    res[mask] = up[mask]          # pixels connus conserves a pleine resolution
    return _marquer(res)


def propose(editor_value, method, comparer):
    img, mask = _prepare(editor_value)
    fn = get_restore(method)
    seeds = [0, 1, 2, 3] if (method in CKPTS or method == VQ_NAME) else [0]
    t0 = time.time()
    sorties = [(_restaurer(fn, img, mask, s), f"{method} : proposition {i + 1} (restauration générée)")
               for i, s in enumerate(seeds)]
    dt = time.time() - t0
    if comparer and method != "Telea":
        sorties.append((_restaurer(B.restore_telea, img, mask, 0), "Telea (comparaison, restauration générée)"))
    info = (f"**{method}** : {len(seeds)} proposition(s) en {dt:.2f} s, "
            f"{mask.mean() * 100:.1f} % de l'image reconstruite. "
            "Toutes les sorties sont des restaurations générées : des hypothèses plausibles, pas l'original.")
    return sorties, info


def build_ui():
    with gr.Blocks() as demo:
        gr.Markdown("# Restauration de zelliges par inpainting\n"
                    "Charge une image, peins en rouge la zone à reconstruire, choisis la méthode. "
                    "Les résultats sont des **restaurations générées**, pas des reconstitutions historiques.")
        ed = gr.ImageEditor(type="numpy", brush=gr.Brush(colors=["#ff0000"]), label="Image et zone à reconstruire")
        meth = gr.Radio(["Telea", "Navier-Stokes", "GAN (sans diversité)", "GAN + diversité", "VQ-VAE + PixelCNN"],
                        value="GAN + diversité", label="Méthode")
        cmp_ = gr.Checkbox(value=True, label="Ajouter la comparaison avec Telea")
        out = gr.Gallery(columns=4, label="Propositions (générées)")
        txt = gr.Markdown()
        gr.Button("Proposer des complétions").click(propose, [ed, meth, cmp_], [out, txt])
    return demo


if __name__ == "__main__":
    build_ui().launch()
