#!/usr/bin/env python3
"""LBP-family baselines under the FLEX-LBP protocol (V11 reviewer request: compare with other LBP descriptors).

Same train/test splits as the saved FLEX-LBP bundles, test images in the same order (checked label by label), same 128x128 RGB
inputs (PIL bilinear resize), grayscale = BT.601 luminance rounded to 8 bits as in the paper's LBP^riu2 anchor.
Every descriptor uses the default parameters of its paper; nothing is tuned on our data.

  LBPriu2  the paper's anchor, imported from scripts/run_classical_lbpu2_baseline.py: (8,1)+(8,2)+(16,2), 38 dims
  CLBP     CLBP_S/M/C joint histogram, riu2 (Guo, Zhang and Zhang, 2010): (8,1)+(16,2)+(24,3), 2,200 dims
  LTP      upper and lower riu2 histograms, t = 5 gray levels (Tan and Triggs, 2010): (8,1)+(16,2)+(24,3), 108 dims
  MRELBP   joint CI/NI/RD histogram, riu2, template 2 of Liu et al. (2016): rings r = 2,4,6,8 against inner rings
           1,3,5,7, p = 8, median windows w_c = 3, w_r = 3,5,7,9 (inner rings 3,3,5,7), 800 dims
  BSIF     8-bit codes of the natural-image ICA filters of Kannala and Rahtu (2012) at sizes 7, 11 and 15, circular
           border as in the authors' code, 768 dims (filters in baselines_external/bsif_texturefilters)
Each descriptor is computed on the luminance image ('gray') and on R, G and B separately ('rgb', concatenated).
Readouts: chi-square 1-NN on the per-scale L1-normalized histograms (the native readout of these papers) and the
paper's standardized Euclidean 1-NN. Test predictions are saved for McNemar tests against FLEX-LBP.

Usage: lbp_family_baselines.py [--datasets NB KTH ...] [--check]   (--check runs the self-tests only)"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from scipy.ndimage import median_filter

ROOT = Path("/home-local/malimoussa/Code/LBP storm idea"); sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/lbp_family_baselines"; CACHE = OUT / "cache"
_spec = importlib.util.spec_from_file_location("clbase", ROOT / "scripts/run_classical_lbpu2_baseline.py")
clbase = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(clbase)
torch.set_num_threads(4)

PP = "reports/controlled_accuracy_push/{r}/{r}_uniform_u2_powernorm_a0p7/descriptors.npz"
DATASETS = {  # name -> (data_dir, train split, test split, image_dir, Fixed run whose bundle fixes the image order)
    "NB": ("datasets/NewBarkTex", "000/train.txt", "000/test.txt", "images", "cap_proxy_newbark_fixed"),
    "KTH": ("datasets/kthtips2/KTH-TIPS2-b", None, "sample_a", None, "cap_proxy_kth_sa_fixed"),
    "TC13": ("datasets/Outex", "000/train.txt", "000/test.txt", "", "cap20_proxy_outex10_fixed"),
    "TC31": ("datasets/Outex_TC_00031", "000/train.txt", "000/test.txt", "Outex-TC-00031/images", "cap_proxy_outex31_fixed"),
    "TC32": ("datasets/Outex_TC_00032", "000/train.txt", "000/test.txt", "Outex-TC-00032/images", "cap_proxy_outex32_fixed"),
    "PAQ": ("datasets/Paquet", "000/train.txt", "000/test.txt", "", "cap20_proxy_paquet_fixed"),
    "USP": ("datasets/USPtex", "000/train.txt", "000/test.txt", "images", "cap20_proxy_usptex_fixed"),
    "TC34": ("datasets/Outex_TC_00034", "000/train.txt", "000/test.txt", "Outex-TC-00034/images", "cap20_proxy_outex34_fixed"),
}
PAPER_ANCHOR = {"NB": 60.66, "KTH": 62.73, "TC13": 69.26, "TC31": 63.60, "TC32": 13.24, "PAQ": 37.72, "USP": 72.43, "TC34": 63.93}


# ----------------------------------------------------------------------------------------------- data
def load_dataset(name):
    """uint8 RGB images (N, 128, 128, 3) and labels; test images in the order of the saved FLEX-LBP bundles (cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"{name}.npz"
    if cf.exists():
        z = np.load(cf)
        return z["xtr"], z["ytr"], z["xte"], z["yte"]
    data_dir, trs, tes, idir, run = DATASETS[name]
    if name == "KTH":
        from utils.kthtips2_loader import KTHTIPS2Dataset, KTHTIPS2TestDataset
        tr = KTHTIPS2Dataset(root_dir=ROOT / data_dir, test_sample=tes, image_size=128, pixel_range=(0, 1),
                             validation_split=0.0, is_validation=False)
        te = KTHTIPS2TestDataset(root_dir=ROOT / data_dir, test_sample=tes, image_size=128, pixel_range=(0, 1))

        def grab(ds):
            xs, ys = [], []
            for i in range(len(ds)):
                t, y = ds[i]
                xs.append(np.round(t.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)); ys.append(int(y))
            return np.stack(xs), np.asarray(ys, dtype=np.int64)
        xtr, ytr = grab(tr); xte, yte = grab(te)
    else:
        def grab(split):
            xs, ys = [], []
            for rel, y in clbase.parse_split_lines(ROOT / data_dir / split):
                img = clbase.load_rgb_image(clbase.resolve_image_path(ROOT / data_dir, idir, rel), 128)
                xs.append(np.round(img * 255.0).astype(np.uint8)); ys.append(int(y))
            return np.stack(xs), np.asarray(ys, dtype=np.int64)
        xtr, ytr = grab(trs); xte, yte = grab(tes)
    b = np.load(ROOT / PP.format(r=run))
    # test order must match the bundle (McNemar pairs test images); the bundles store training images shuffled
    assert np.array_equal(yte, b["test_labels"]), f"{name}: test label order differs from the bundle"
    assert np.array_equal(np.sort(ytr), np.sort(b["train_labels"])), f"{name}: training labels differ from the bundle"
    np.savez_compressed(cf, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


def luminance(x):
    """BT.601 luminance rounded to 8 bits, exactly as the paper's anchor (scripts/run_classical_lbpu2_baseline.py)."""
    f = x.astype(np.float32) / 255.0
    return np.clip(np.round((0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]) * 255.0), 0, 255).astype(np.float32)


# ----------------------------------------------------------------------------------------------- operators
def ring(img, P, R, m):
    """Bilinear samples of a batch (B,H,W) on a circle of radius R around every center at least m pixels from the
    border: (B,P,H-2m,W-2m). Positions follow Ojala et al. (2002): (-R sin(2 pi p/P), R cos(2 pi p/P))."""
    B, H, W = img.shape; h, w = H - 2 * m, W - 2 * m
    out = np.empty((B, P, h, w), np.float32)
    for p in range(P):
        a = 2 * np.pi * p / P
        dy, dx = round(-R * np.sin(a), 6), round(R * np.cos(a), 6)
        y0, x0 = int(np.floor(dy)), int(np.floor(dx)); fy, fx = dy - y0, dx - x0

        def at(oy, ox):
            return img[:, m + oy:m + oy + h, m + ox:m + ox + w]
        if fy < 1e-6 and fx < 1e-6:
            out[:, p] = at(y0, x0)
        else:
            out[:, p] = ((1 - fy) * (1 - fx) * at(y0, x0) + (1 - fy) * fx * at(y0, x0 + 1)
                         + fy * (1 - fx) * at(y0 + 1, x0) + fy * fx * at(y0 + 1, x0 + 1))
    return out


def riu2(bits):
    """Rotation-invariant uniform mapping of (B,P,h,w) bits: number of ones if at most 2 transitions, else P+1."""
    b = bits.astype(np.int16); P = b.shape[1]
    u = np.abs(b - np.roll(b, 1, axis=1)).sum(1)
    return np.where(u <= 2, b.sum(1), P + 1)


def hist(codes, nb):
    """Per-image L1-normalized histograms of integer code maps (B,h,w) -> (B,nb)."""
    B = codes.shape[0]
    idx = (codes.reshape(B, -1) + nb * np.arange(B)[:, None]).ravel()
    hh = np.bincount(idx, minlength=B * nb).reshape(B, nb).astype(np.float32)
    return hh / hh.sum(1, keepdims=True)


def lbp_riu2(img, scales=((8, 1), (8, 2), (16, 2))):
    """Own riu2 LBP, used only by the self-test against skimage (the anchor itself is imported)."""
    H = img.shape[1]; out = []
    for P, R in scales:
        m = int(np.ceil(R)) + 1
        d = ring(img, P, R, m) - img[:, None, m:H - m, m:H - m]
        out.append(hist(riu2(d >= 0), P + 2))
    return out


def clbp(img):
    H = img.shape[1]; out = []
    for P, R in ((8, 1), (16, 2), (24, 3)):
        m = R + 1
        c = img[:, m:H - m, m:H - m]
        d = ring(img, P, R, m) - c[:, None]
        s = riu2(d >= 0)
        mag = np.abs(d); mm = riu2(mag >= mag.mean(axis=(1, 2, 3), keepdims=True))   # threshold: mean |d| of the image
        cc = (c >= img.mean(axis=(1, 2), keepdims=True)).astype(np.int64)            # threshold: mean gray of the image
        out.append(hist((s * (P + 2) + mm) * 2 + cc, (P + 2) * (P + 2) * 2))
    return out


def ltp(img, t=5.0):
    H = img.shape[1]; out = []
    for P, R in ((8, 1), (16, 2), (24, 3)):
        m = R + 1
        d = ring(img, P, R, m) - img[:, None, m:H - m, m:H - m]
        out += [hist(riu2(d >= t), P + 2), hist(riu2(d <= -t), P + 2)]
    return out


MRE_TEMPLATE = ((2, 3, 1, 3), (4, 5, 3, 3), (6, 7, 5, 5), (8, 9, 7, 7))   # (r, w_r, inner r, inner w)


def mrelbp(img, wc=3):
    H = img.shape[1]; out = []
    med = {w: median_filter(img, size=(1, w, w), mode="reflect") for w in {wc, 3, 5, 7, 9}}
    for r, wr, r1, w1 in MRE_TEMPLATE:
        m = r + wr // 2
        v = ring(med[wr], 8, r, m); u = ring(med[w1], 8, r1, m)
        ni = riu2(v >= v.mean(1, keepdims=True))
        rd = riu2(v >= u)
        cen = med[wc]
        ci = (cen[:, m:H - m, m:H - m] >= cen.mean(axis=(1, 2), keepdims=True)).astype(np.int64)
        out.append(hist((ni * 10 + rd) * 2 + ci, 200))
    return out


_BSIF = {}


def bsif(img, sizes=(7, 11, 15)):
    out = []
    x = torch.as_tensor(img)[:, None]
    for s in sizes:
        if s not in _BSIF:
            f = sio.loadmat(ROOT / f"baselines_external/bsif_texturefilters/ICAtextureFilters_{s}x{s}_8bit.mat")["ICAtextureFilters"]
            _BSIF[s] = torch.as_tensor(np.transpose(f, (2, 0, 1))[:, None].astype(np.float32))   # (8,1,s,s); conv2d = filter2
        r = s // 2
        resp = F.conv2d(F.pad(x, (r, r, r, r), mode="circular"), _BSIF[s])                  # (B,8,H,W)
        codes = ((resp > 0).long() * (2 ** torch.arange(8)).view(1, 8, 1, 1)).sum(1).numpy()
        out.append(hist(codes, 256))
    return out


def anchor(img):
    """The paper's LBP^riu2 anchor, computed by the imported function on each 8-bit gray image."""
    return [np.stack([clbase.extract_multiscale_lbpu2(np.repeat((g / 255.0)[..., None], 3, axis=2)) for g in img])]


DESCRIPTORS = {"LBPriu2": anchor, "CLBP": clbp, "LTP": ltp, "MRELBP": mrelbp, "BSIF": bsif}


def describe(fn, imgs, chunk=64):
    parts = None
    for s in range(0, len(imgs), chunk):
        p = fn(imgs[s:s + chunk])
        parts = [[q] for q in p] if parts is None else [a + [q] for a, q in zip(parts, p)]
    return [np.concatenate(a) for a in parts]           # list of (N, nb) blocks, one per scale / code


# ----------------------------------------------------------------------------------------------- readouts
def chi2_nn(tr, ytr, te):
    tr = torch.as_tensor(tr, dtype=torch.float32); te = torch.as_tensor(te, dtype=torch.float32)
    bs = max(1, int(1.5e8 // (tr.shape[0] * tr.shape[1]))); pred = []
    for i in range(0, len(te), bs):
        x = te[i:i + bs, None]
        num = (x - tr[None]) ** 2; den = x + tr[None]
        pred.append(torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros(())).sum(-1).argmin(1))
    return ytr[torch.cat(pred).numpy()]


def std_nn(tr, ytr, te):
    m, s = tr.mean(0), tr.std(0); s[s < 1e-8] = 1
    a = torch.as_tensor((tr - m) / s, dtype=torch.float32); b = torch.as_tensor((te - m) / s, dtype=torch.float32)
    return ytr[torch.cdist(b, a).argmin(1).numpy()]


# ----------------------------------------------------------------------------------------------- main
def run(name):
    t0 = time.time()
    xtr, ytr, xte, yte = load_dataset(name)
    res, preds = {"n_train": int(len(ytr)), "n_test": int(len(yte))}, {}
    chans = {"gray": (luminance(xtr), luminance(xte)),
             "rgb": tuple([x[..., c].astype(np.float32) for c in range(3)] for x in (xtr, xte))}
    for dname, fn in DESCRIPTORS.items():
        for mode in ("gray", "rgb"):
            if dname == "LBPriu2" and mode == "rgb":
                continue
            t1 = time.time()
            if mode == "gray":
                btr, bte = describe(fn, chans["gray"][0]), describe(fn, chans["gray"][1])
            else:
                btr = sum((describe(fn, ch) for ch in chans["rgb"][0]), [])
                bte = sum((describe(fn, ch) for ch in chans["rgb"][1]), [])
            ftr, fte = np.concatenate(btr, 1), np.concatenate(bte, 1)
            key = f"{dname}_{mode}"
            for ro, f in (("chi2", chi2_nn), ("std", std_nn)):
                p = f(ftr, ytr, fte); preds[f"{key}_{ro}"] = p
                res[f"{key}_{ro}"] = round(100 * float(np.mean(p == yte)), 2)
            res[f"{key}_dims"] = int(ftr.shape[1])
            print(f"{name:5s} {key:13s} dims {ftr.shape[1]:5d}  chi2 1-NN {res[key + '_chi2']:6.2f}  std 1-NN {res[key + '_std']:6.2f}"
                  f"  ({time.time() - t1:.0f} s)", flush=True)
    res["anchor_check"] = "ok" if abs(res["LBPriu2_gray_std"] - PAPER_ANCHOR[name]) < 0.05 else f"MISMATCH (paper {PAPER_ANCHOR[name]})"
    print(f"{name}: paper anchor LBPriu2 {PAPER_ANCHOR[name]:.2f} -> {res['LBPriu2_gray_std']:.2f} [{res['anchor_check']}]  total {time.time() - t0:.0f} s", flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / f"{name}_preds.npz", y_test=yte, **preds)


def check():
    """Self-tests: own riu2 sampling equals skimage's 'uniform' LBP; CLBP, LTP, MRELBP and BSIF histograms are
    invariant to 90-degree rotations (rings map onto rings, so codes rotate and riu2 bins are unchanged)."""
    from skimage.feature import local_binary_pattern
    xtr, _, _, _ = load_dataset("PAQ")
    g = luminance(xtr[:6])
    mine = np.concatenate(lbp_riu2(g), 1)
    ref = []
    for im in g.astype(np.uint8):
        hs = []
        for P, R in ((8, 1), (8, 2), (16, 2)):
            m = int(np.ceil(R)) + 1
            c = local_binary_pattern(im, P, R, method="uniform")[m:-m, m:-m]
            hh = np.bincount(c.astype(int).ravel(), minlength=P + 2).astype(np.float32); hs.append(hh / hh.sum())
        ref.append(np.concatenate(hs))
    print("riu2 sampling vs skimage: max |diff| =", float(np.abs(mine - np.stack(ref)).max()))
    rot = np.ascontiguousarray(np.rot90(g, 1, axes=(1, 2)))
    for dname in ("CLBP", "LTP", "MRELBP", "BSIF"):
        a = np.concatenate(DESCRIPTORS[dname](g), 1); b = np.concatenate(DESCRIPTORS[dname](rot), 1)
        print(f"{dname}: dims {a.shape[1]}, rows sum to {np.round(a.sum(1)[:2], 3)}, 90-degree rotation max |diff| = {float(np.abs(a - b).max()):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check:
        check()
    else:
        for n in a.datasets:
            run(n)
