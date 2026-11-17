"""Tests rapides (CPU, quelques secondes) : python -m pytest tests/ -q  ou  python tests/test_vq_pixelcnn.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.pixelcnn import PixelCNN, VQRestorer, masked_ce  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402


def small_models(K=32):
    torch.manual_seed(0)
    vq = VQVAE(K=K, D=16, hidden=32, n_res=1).eval()
    pc = PixelCNN(K=K, ch=32, n_blocks=3).eval()
    return vq, pc


def test_vqvae_shapes():
    vq, _ = small_models()
    x = torch.rand(2, 3, 128, 128) * 2 - 1
    rec, loss, idx = vq(x)
    assert rec.shape == x.shape and idx.shape == (2, 32, 32) and loss.ndim == 0
    assert vq.decode_codes(idx).shape == x.shape
    assert idx.max() < vq.K


def test_pixelcnn_is_causal():
    """Changer le code en (i,j) ne doit changer aucun logit situé avant ou en (i,j)."""
    _, pc = small_models()
    B, h, w = 1, 8, 8
    codes = torch.randint(0, pc.K, (B, h, w))
    cond = torch.randint(0, pc.K, (B, h, w))
    mask = torch.zeros(B, h, w, dtype=torch.bool)
    ref = pc(codes, cond, mask)
    i, j = 4, 3
    c2 = codes.clone(); c2[0, i, j] = (c2[0, i, j] + 1) % pc.K
    new = pc(c2, cond, mask)
    diff = (ref - new).abs().amax(1)[0]            # (h,w)
    flat = diff.flatten()
    pos = i * w + j
    assert flat[: pos + 1].max() < 1e-6, "fuite du futur dans le flux causal"
    assert flat[pos + 1:].max() > 1e-6, "le flux causal ne réagit à rien (suspect)"


def test_context_stream_sees_future():
    """Le flux de contexte doit voir les codes connus situés APRÈS la case courante."""
    _, pc = small_models()
    h = w = 8
    codes = torch.randint(0, pc.K, (1, h, w))
    cond = torch.randint(0, pc.K, (1, h, w))
    mask = torch.zeros(1, h, w, dtype=torch.bool); mask[0, 2, 2] = True
    ref = pc(codes, cond, mask)
    c2 = cond.clone(); c2[0, 6, 6] = (c2[0, 6, 6] + 1) % pc.K
    new = pc(codes, c2, mask)
    assert (ref - new).abs()[0, :, 2, 2].max() > 1e-7


def test_masked_ce_ignores_unmasked():
    logits = torch.randn(1, 8, 4, 4)
    target = torch.randint(0, 8, (1, 4, 4))
    m = torch.zeros(1, 4, 4, dtype=torch.bool); m[0, 1, 1] = True
    t2 = target.clone(); t2[0, 0, 0] = (t2[0, 0, 0] + 1) % 8
    assert torch.isclose(masked_ce(logits, target, m), masked_ce(logits, t2, m))


def _img_mask():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    mask = np.zeros((128, 128), np.uint8); mask[40:72, 40:72] = 1
    return img, mask


def test_restore_preserves_known_pixels_and_seeds():
    vq, pc = small_models()
    r = VQRestorer(vq, pc, device="cpu", top_k=8)
    img, mask = _img_mask()
    a = r.restore(img, mask, seed=0)
    b = r.restore(img, mask, seed=0)
    c = r.restore(img, mask, seed=1)
    assert a.dtype == np.uint8 and a.shape == img.shape
    assert (a[mask == 0] == img[mask == 0]).all(), "pixels connus modifiés"
    assert (a == b).all(), "même graine -> même résultat"
    assert (a != c).any(), "graine différente -> proposition différente"


def test_restore_batch_matches_single_and_other_size():
    vq, pc = small_models()
    r = VQRestorer(vq, pc, device="cpu", top_k=8)
    img, mask = _img_mask()
    batch = r.restore_batch(img, mask, [0, 1, 2, 3])
    assert len(batch) == 4
    single = r.restore(img, mask, seed=2)
    assert np.abs(batch[2].astype(int) - single.astype(int)).max() <= 2   # écart numérique minime
    big = np.kron(img, np.ones((2, 2, 1), np.uint8)); bmask = np.kron(mask, np.ones((2, 2), np.uint8))
    out = r.restore(big, bmask, seed=0)
    assert out.shape == big.shape and (out[bmask == 0] == big[bmask == 0]).all()


def test_fast_sampling_equals_full_forward():
    """L'échantillonnage accéléré (contexte précalculé + lignes tronquées) == boucle naïve."""
    import torch.nn.functional as F
    vq, pc = small_models()
    r = VQRestorer(vq, pc, device="cpu", top_k=8, temperature=1.0)
    img, mask = _img_mask()
    fast = r.restore(img, mask, seed=3)

    x = torch.from_numpy(img).float().permute(2, 0, 1)[None] / 127.5 - 1
    m = torch.from_numpy(mask).float()[None, None]
    dam = vq.encode_codes(x * (1 - m)); mc = F.max_pool2d(m, 4)[:, 0] > 0
    codes = dam.clone(); g = torch.Generator(); g.manual_seed(3)
    from src.models.pixelcnn import _top_k_filter
    with torch.no_grad():
        for i, j in mc[0].nonzero().tolist():
            lg = _top_k_filter(pc(codes, dam, mc)[:, :, i, j], 8)
            gum = -torch.log(-torch.log(torch.rand(pc.K, generator=g).clamp(1e-10, 1 - 1e-10)))
            codes[:, i, j] = (lg + gum).argmax(-1)
        dec = vq.decode_codes(codes)
    o = ((dec[0].permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    slow = np.where((mask > 0)[..., None], o, img)
    assert np.abs(fast.astype(int) - slow.astype(int)).max() <= 2


def test_make_restore_from_checkpoints(tmp_path=None):
    import tempfile, os
    from src.models.pixelcnn import make_restore
    d = tempfile.mkdtemp()
    cv = dict(K=32, D=16, hidden=32, n_res=1, beta=0.25, ema=True)
    cp = dict(K=32, ch=32, n_blocks=2, k=3, use_mask=True)
    vq, pc = VQVAE(**cv), PixelCNN(**cp)
    torch.save({"config": cv, "model": vq.state_dict()}, os.path.join(d, "vq.pt"))
    torch.save({"config": cp, "model": pc.state_dict()}, os.path.join(d, "pc.pt"))
    fn = make_restore(os.path.join(d, "vq.pt"), os.path.join(d, "pc.pt"), device="cpu")
    img, mask = _img_mask()
    out = fn(img, mask, 1)
    assert out.shape == img.shape and (out[mask == 0] == img[mask == 0]).all()


def test_reset_dead_codes_is_selective():
    """Régression : avec un usage réaliste (inégal), on ne doit réinitialiser que les codes vraiment morts."""
    from src.models.vqvae import VectorQuantizer
    torch.manual_seed(0)
    vq = VectorQuantizer(K=512, D=8, ema=True)
    usage = torch.exp(1.2 * torch.randn(512))            # usage très inégal (log-normal)
    vq.cluster_size.copy_(usage / usage.mean() * 64)     # moyenne : 64 vecteurs par code
    vq.cluster_size[:5] = 0.0                            # 5 codes réellement morts
    n = vq.reset_dead_codes(torch.randn(4, 8, 8, 8))
    assert 5 <= n <= 30, f"{n} codes réinitialisés (attendu : les 5 morts + très peu d'autres)"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)
