"""Metriques : PSNR, SSIM, LPIPS sur l'image entiere ou sur la zone masquee."""
import numpy as np, torch, lpips
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim

PSNR_MAX = 100.0   # plafond pour eviter les valeurs infinies
_lp = None


def _get_lp():
    global _lp
    if _lp is None:
        _lp = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda().eval()
    return _lp


def to_t(img):
    # (H, W, 3) uint8 -> (1, 3, H, W) float dans [-1, 1], sur GPU
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 127.5 - 1.0
    return t[None].cuda()


def _lpips_map(pred, gt):
    with torch.no_grad():
        return _get_lp()(to_t(pred), to_t(gt))[0, 0].cpu().numpy()   # (H, W)


def scores(pred, gt):
    # Image entiere -> (psnr, ssim, lpips)
    p = min(_psnr(gt, pred, data_range=255), PSNR_MAX)
    s = _ssim(gt, pred, channel_axis=2, data_range=255)
    return float(p), float(s), float(_lpips_map(pred, gt).mean())


def scores_masked(pred, gt, mask):
    # Zone masquee seule (mask = 1 la ou il manquait des pixels) -> (psnr, ssim, lpips)
    m = np.asarray(mask) > 0
    diff = (pred.astype(np.float64) - gt.astype(np.float64))[m]
    mse = float((diff ** 2).mean())
    p = PSNR_MAX if mse == 0 else min(10 * np.log10(255.0 ** 2 / mse), PSNR_MAX)
    _, smap = _ssim(gt, pred, channel_axis=2, data_range=255, full=True)
    s = float(smap.mean(axis=2)[m].mean())
    l = float(_lpips_map(pred, gt)[m].mean())
    return float(p), s, l
