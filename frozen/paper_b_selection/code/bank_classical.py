#!/usr/bin/env python3
"""Paper B, pilot B1: a bank of classical, widely cited texture descriptors (no FLEX-LBP), cached per benchmark.

Images, splits and test order are those of the published benchmarks used in Paper A (scripts/lbp_family_baselines.py,
load_dataset: cached 128x128 RGB images). Every descriptor keeps the default parameters of its paper; nothing is tuned.
Families (computed on each RGB channel unless stated; histograms L1-normalized per scale):
  LBP      riu2, (P,R) = (8,1)+(8,2)+(16,2) (Ojala et al. 2002)                                      38 per channel
  CLBP     joint S/M/C riu2 histogram, (8,1)+(16,2)+(24,3) (Guo et al. 2010)                       2,200 per channel
  LTP      upper and lower riu2 histograms, t = 5 gray levels, same scales (Tan and Triggs 2010)   108 per channel
  OCLBP    LBP riu2 between the channel pairs R-G, R-B, G-B, centre in the first channel
           (opponent color LBP, Maenpaa and Pietikainen 2004), (8,1)+(8,2)+(16,2)                 114
  LPQ      7x7 short-term Fourier transform, decorrelated (rho = 0.9), 256 codes (Ojansivu and Heikkila 2008)
                                                                                                    256 per channel
  BSIF     natural-image ICA filters 7, 11, 15, 8 bits (Kannala and Rahtu 2012)                    768 per channel
  MRELBP   template 2 of Liu et al. (2016)                                                         800 per channel
  GLCM     Haralick-type properties (contrast, dissimilarity, homogeneity, energy, correlation, ASM),
           distances 1, 2, 4, angles 0/45/90/135 degrees, 32 gray levels (Haralick et al. 1973)    72 per channel
  Gabor    mean and standard deviation of the response magnitude, 4 frequencies (0.05-0.4 cycles/pixel)
           x 6 orientations (Manjunath and Ma 1996)                                                48 per channel
  Color    mean, standard deviation and skewness of R, G, B, H, S, V, L*, a*, b* (color moments) 27
  ResNet50 frozen ImageNet ResNet-50 (V1 weights, 224x224 input), pool5, L2-normalized (He et al. 2016)  2,048
Output: paper_b_selection/results/bank/<dataset>.npz (one train and one test matrix per family, labels) and, for the
selection code (scripts/fs_benchmark.py, run_one(bundle=...)), bundles <dataset>_<variant>/descriptors.npz:
  classical  all handcrafted families concatenated
  deep       ResNet50 alone
  all        classical + deep
Usage: bank_classical.py [--datasets NB KTH ...]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import skew
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import gabor_kernel

ROOT = Path("/home-local/malimoussa/Code/LBP storm idea"); sys.path.insert(0, str(ROOT / "scripts"))
import lbp_family_baselines as L  # noqa: E402
import v13_resnet50_baseline as R  # noqa: E402

OUT = ROOT / "paper_b_selection/results/bank"; OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["NB", "KTH", "TC13", "TC31", "PAQ", "USP", "TC32", "TC34"]
HANDCRAFTED = ["LBP", "CLBP", "LTP", "OCLBP", "LPQ", "BSIF", "MRELBP", "GLCM", "Gabor", "Color"]


# ----------------------------------------------------------------------------------------------- per-channel families
def per_channel(fn, imgs):
    """fn on each RGB channel (float32 in [0,255], batches of 64), blocks concatenated: (N, dims)."""
    return np.concatenate([np.concatenate(L.describe(fn, imgs[..., c].astype(np.float32)), 1) for c in range(3)], 1)


def oclbp(imgs, scales=((8, 1), (8, 2), (16, 2))):
    """Inter-channel LBP riu2: neighbors in channel j thresholded against the centre in channel i."""
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        blocks = []
        for s in range(0, len(imgs), 64):
            a = imgs[s:s + 64, ..., i].astype(np.float32); b = imgs[s:s + 64, ..., j].astype(np.float32); H = a.shape[1]; hs = []
            for P, Rr in scales:
                m = int(np.ceil(Rr)) + 1
                d = L.ring(b, P, Rr, m) - a[:, None, m:H - m, m:H - m]
                hs.append(L.hist(L.riu2(d >= 0), P + 2))
            blocks.append(np.concatenate(hs, 1))
        out.append(np.concatenate(blocks))
    return np.concatenate(out, 1)


def _lpq_filters(win=7, rho=0.9):
    """Separable STFT filters and the whitening matrix of lpq.m (Ojansivu and Heikkila 2008)."""
    r = (win - 1) // 2; x = np.arange(-r, r + 1); a = 1.0 / win
    w0 = np.ones_like(x, dtype=complex); w1 = np.exp(-2j * np.pi * x * a); w2 = np.conj(w1)
    pairs = [(w0, w1), (w1, w0), (w1, w1), (w1, w2)]                    # (column filter, row filter) as in lpq.m
    xp, yp = np.meshgrid(np.arange(1, win + 1), np.arange(1, win + 1)); pp = np.stack([xp.ravel(order="F"), yp.ravel(order="F")], 1)   # column-major, as xp(:) in MATLAB
    C = rho ** np.sqrt(((pp[:, None, :] - pp[None, :, :]) ** 2).sum(-1))
    M = []
    for c, rw in pairs:
        q = np.outer(c, rw); M += [np.real(q).ravel(order="F"), np.imag(q).ravel(order="F")]
    M = np.array(M); D = M @ C @ M.T
    A = np.diag([1.000007, 1.000006, 1.000005, 1.000004, 1.000003, 1.000002, 1.000001, 1.0])
    _, _, Vt = np.linalg.svd(A @ D @ A)
    return pairs, Vt.T


_LPQ = {}


def lpq(img):
    """LPQ codes of a batch (B,H,W) as lpq.m with conv2 'valid' (true convolution), decorrelated; 256-bin histogram."""
    if "f" not in _LPQ:
        _LPQ["f"] = _lpq_filters()
    pairs, V = _LPQ["f"]
    x = torch.as_tensor(img, dtype=torch.float64)[:, None]
    resp = []
    for c, rw in pairs:
        # complex separable convolution: column filter c (vertical), then row filter rw (horizontal); flip for true conv
        kc = torch.as_tensor(np.flip(c).copy()); kr = torch.as_tensor(np.flip(rw).copy())
        def conv(t, k, vertical):
            kk = k.view(1, 1, -1, 1) if vertical else k.view(1, 1, 1, -1)
            return F.conv2d(t, kk)
        cr, ci = conv(x, kc.real, True), conv(x, kc.imag, True)                  # x * c (real input)
        rr_, ri = kr.real, kr.imag                                                 # (cr + i ci) * (rr_ + i ri)
        re = conv(cr, rr_, False) - conv(ci, ri, False); im = conv(cr, ri, False) + conv(ci, rr_, False)
        resp += [re[:, 0], im[:, 0]]
    fr = torch.stack(resp, -1)                                                      # (B,h,w,8)
    fr = fr @ torch.as_tensor(V, dtype=torch.float64)                               # whitening: (V.' * f.').'
    codes = ((fr > 0).long() * (2 ** torch.arange(8)).view(1, 1, 1, 8)).sum(-1).numpy()
    return [L.hist(codes, 256)]


def glcm(img, levels=32, dists=(1, 2, 4), angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)):
    props = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"); out = []
    for g in img:
        q = np.clip((g * levels / 256.0).astype(np.uint8), 0, levels - 1)
        P = graycomatrix(q, distances=list(dists), angles=list(angles), levels=levels, symmetric=True, normed=True)
        out.append(np.concatenate([graycoprops(P, p).ravel() for p in props]))
    return [np.nan_to_num(np.asarray(out, np.float32))]


_GABOR = {}


def gabor(img, freqs=(0.05, 0.1, 0.2, 0.4), n_orient=6):
    """Mean and std of |response| of complex Gabor kernels (skimage.filters.gabor_kernel), FFT convolution."""
    B, H, W = img.shape
    if (H, W) not in _GABOR:
        ks = []
        for f in freqs:
            for o in range(n_orient):
                k = gabor_kernel(f, theta=np.pi * o / n_orient)
                K = np.zeros((H, W), complex); kh, kw = k.shape
                K[:min(kh, H), :min(kw, W)] = k[:min(kh, H), :min(kw, W)]
                K = np.roll(K, (-(min(kh, H) // 2), -(min(kw, W) // 2)), (0, 1)); ks.append(np.fft.fft2(K))
        _GABOR[(H, W)] = torch.as_tensor(np.stack(ks))
    G = _GABOR[(H, W)]
    X = torch.fft.fft2(torch.as_tensor(img - img.mean(axis=(1, 2), keepdims=True), dtype=torch.float64))
    mag = torch.fft.ifft2(X[:, None] * G[None]).abs()                               # (B, K, H, W), circular
    return [torch.cat([mag.mean((2, 3)), mag.std((2, 3))], 1).numpy().astype(np.float32)]


def color_moments(imgs):
    out = []
    for x in imgs:
        f = x.astype(np.float64) / 255.0
        chans = np.concatenate([f, rgb2hsv(f), rgb2lab(f)], -1).reshape(-1, 9)
        out.append(np.concatenate([chans.mean(0), chans.std(0), np.nan_to_num(skew(chans, axis=0))]))
    return np.asarray(out, np.float32)


def resnet(imgs, _m={}):
    if "m" not in _m:
        _m["m"] = R.model_for("IMAGENET1K_V1")
    return R.features(_m["m"], imgs, 224).astype(np.float32)


FAMILIES = {
    "LBP": lambda x: per_channel(L.lbp_riu2, x), "CLBP": lambda x: per_channel(L.clbp, x), "LTP": lambda x: per_channel(L.ltp, x),
    "OCLBP": oclbp, "LPQ": lambda x: per_channel(lpq, x), "BSIF": lambda x: per_channel(L.bsif, x),
    "MRELBP": lambda x: per_channel(L.mrelbp, x), "GLCM": lambda x: per_channel(glcm, x), "Gabor": lambda x: per_channel(gabor, x),
    "Color": color_moments, "ResNet50": resnet,
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", default=DATASETS); args = ap.parse_args()
    dims = {}
    for d in args.datasets:
        xtr, ytr, xte, yte = L.load_dataset(d); store = {"ytr": ytr, "yte": yte}; t0 = time.time()
        for name, fn in FAMILIES.items():
            t1 = time.time(); store[f"xtr_{name}"], store[f"xte_{name}"] = fn(xtr), fn(xte)
            dims[name] = int(store[f"xtr_{name}"].shape[1])
            print(f"{d:5s} {name:8s} dims {dims[name]:5d} ({time.time() - t1:.0f} s)", flush=True)
        np.savez_compressed(OUT / f"{d}.npz", **store)
        for variant, fams in (("classical", HANDCRAFTED), ("deep", ["ResNet50"]), ("all", HANDCRAFTED + ["ResNet50"])):
            b = OUT / f"{d}_{variant}"; b.mkdir(exist_ok=True)
            np.savez(b / "descriptors.npz", train_descriptors=np.concatenate([store[f"xtr_{f}"] for f in fams], 1).astype(np.float64),
                     train_labels=ytr, test_descriptors=np.concatenate([store[f"xte_{f}"] for f in fams], 1).astype(np.float64), test_labels=yte)
        print(f"{d}: done in {time.time() - t0:.0f} s", flush=True)
    (OUT / "bank_dims.json").write_text(json.dumps({"dims": dims, "families_classical": HANDCRAFTED,
                                                    "classical_total": int(sum(dims[f] for f in HANDCRAFTED))}, indent=1))


if __name__ == "__main__":
    main()
