"""Pertes du GAN d'inpainting."""
import torch
import torch.nn.functional as F


def masked_l1(fake, img, m):
    # L1 moyen sur les pixels masques uniquement (comparable d'une surface de masque a l'autre)
    return ((fake - img).abs() * m).sum() / (m.sum() * img.shape[1] + 1e-8)


def g_loss(D, img, fake, m, lam=100.0):
    comp = img * (1 - m) + fake * m
    logits = D(comp)
    adv = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    rec = masked_l1(fake, img, m)
    return lam * rec + adv, rec.detach(), adv.detach()


def d_loss(D, img, fake, m, real_label=1.0):
    comp = (img * (1 - m) + fake * m).detach()
    lr, lf = D(img), D(comp)
    real = F.binary_cross_entropy_with_logits(lr, torch.full_like(lr, real_label))
    fakel = F.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf))
    return 0.5 * (real + fakel)
