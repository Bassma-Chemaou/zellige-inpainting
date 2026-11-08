# Boucle d'entrainement du GAN d'inpainting (U-Net + PatchGAN)
import os, time, json, random
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
import src.data.datasets as D
import src.models.unet_gan as U
import src.losses as L
import src.metrics as MT


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def validate(G, val_sets, dev, bs=64):
    # LPIPS et PSNR calcules sur la zone masquee seule, bruit fixe pour la reproductibilite
    lp = MT._get_lp()
    G.eval()
    gen = torch.Generator(device=dev).manual_seed(0)
    detail, all_l, all_p = {}, [], []
    for name, ds in val_sets.items():
        ls, ps = [], []
        for x, m in DataLoader(ds, batch_size=bs, shuffle=False):
            x, m = x.to(dev), m.to(dev)
            noise = torch.randn(m.shape, generator=gen, device=dev)
            comp = U.compose(x, G(x, m, noise), m)
            den = m.sum((1, 2, 3))
            ls.append(((lp(comp, x) * m).sum((1, 2, 3)) / den).cpu())
            mse = ((((comp - x) * 127.5) ** 2) * m).sum((1, 2, 3)) / (den * 3)
            ps.append((10 * torch.log10(255.0 ** 2 / mse.clamp_min(1e-8))).clamp(max=100).cpu())
        detail[name] = (torch.cat(ls).mean().item(), torch.cat(ps).mean().item())
        all_l.append(detail[name][0]); all_p.append(detail[name][1])
    return float(np.mean(all_l)), float(np.mean(all_p)), detail


def train(cfg):
    dev = "cuda"
    set_seed(cfg["seed"])
    name = cfg["name"]
    ck = os.path.join("checkpoints", name)
    os.makedirs(ck, exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)

    G = U.UNetG(noise=cfg["noise"]).to(dev)
    Dn = U.PatchD().to(dev)
    optG = torch.optim.Adam(G.parameters(), cfg["lr_g"], betas=(0.5, 0.999))
    optD = torch.optim.Adam(Dn.parameters(), cfg["lr_d"], betas=(0.5, 0.999))

    ds = D.InpaintTrain(cfg["size"], tuple(cfg["train_ratios"]), seed=cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    dl = DataLoader(ds, batch_size=cfg["batch"], shuffle=True, num_workers=cfg["num_workers"],
                    drop_last=True, worker_init_fn=D.seed_worker, generator=gen)
    val_sets = {f"{k}_{int(r * 100)}": D.InpaintFixed("val", k, r, cfg["size"])
                for k in D.KINDS for r in cfg["val_ratios"]}

    hist, start, best = [], 0, float("inf")
    last = os.path.join(ck, "last.pth")
    if cfg.get("resume", True) and os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=False)
        G.load_state_dict(s["G"]); Dn.load_state_dict(s["D"])
        optG.load_state_dict(s["optG"]); optD.load_state_dict(s["optD"])
        start, best, hist = s["epoch"], s["best"], s["hist"]
        print(f"Reprise depuis l'epoque {start} (meilleur LPIPS val : {best:.4f})")

    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for ep in range(start, cfg["epochs"]):
        G.train(); Dn.train(); t0 = time.time()
        acc, n = np.zeros(4), 0
        for x, m in dl:
            x, m = x.to(dev), m.to(dev)
            z1 = torch.randn_like(m)
            fake = G(x, m, z1)
            lD = L.d_loss(Dn, x, fake, m, cfg["real_label"])
            optD.zero_grad(set_to_none=True); lD.backward(); optD.step()
            lG, rec, adv = L.g_loss(Dn, x, fake, m, cfg["lam"])
            if cfg.get("ms_weight", 0) > 0:
                # regularisation de diversite : deux bruits differents doivent donner
                # des sorties differentes dans la zone masquee (variante hinge du "mode seeking")
                z2 = torch.randn_like(m)
                fake2 = G(x, m, z2)
                num = ((fake - fake2).abs() * m).sum() / (m.sum() * 3 + 1e-8)
                den = (z1 - z2).abs().mean()
                lG = lG + cfg["ms_weight"] * torch.relu(cfg["ms_tau"] - num / den)
            optG.zero_grad(set_to_none=True); lG.backward(); optG.step()
            acc += [lD.item(), lG.item(), rec.item(), adv.item()]; n += 1
        acc = [float(v) for v in acc / n]
        v_lp, v_psnr, _ = validate(G, val_sets, dev)
        row = dict(epoch=ep + 1, loss_d=acc[0], loss_g=acc[1], l1_masque=acc[2],
                   adv_g=acc[3], val_lpips=v_lp, val_psnr=v_psnr, temps_s=time.time() - t0)
        hist.append(row)
        est_meilleur = v_lp < best
        if est_meilleur:
            best = v_lp
            torch.save({"G": G.state_dict(), "epoch": ep + 1, "val_lpips": v_lp,
                        "noise": cfg["noise"]}, os.path.join(ck, "best.pth"))
        if (ep + 1) % cfg["save_every"] == 0 or ep + 1 == cfg["epochs"]:
            torch.save({"G": G.state_dict(), "D": Dn.state_dict(), "optG": optG.state_dict(),
                        "optD": optD.state_dict(), "epoch": ep + 1, "best": best, "hist": hist}, last)
        print(f"ep {ep + 1:3d} | D {acc[0]:.3f} | G adv {acc[3]:.3f} | L1 {acc[2]:.4f} | "
              f"val LPIPS {v_lp:.4f} | val PSNR {v_psnr:.2f} | {time.time() - t0:.1f}s"
              + (" *" if est_meilleur else ""))

    df = pd.DataFrame(hist)
    df.to_csv(f"results/tables/{name}_historique.csv", index=False)
    info = dict(name=name, params_G=U.count_params(G), params_D=U.count_params(Dn),
                vram_max_go=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                duree_session_s=round(time.time() - t_start, 1),
                meilleure_epoque=int(df.loc[df.val_lpips.idxmin(), "epoch"]),
                meilleur_val_lpips=float(df.val_lpips.min()))
    with open(f"results/tables/{name}_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("\n", info)
    return df
