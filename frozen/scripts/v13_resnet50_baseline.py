#!/usr/bin/env python3
"""Frozen ImageNet ResNet-50 as a calibration reference for FLEX-LBP (option B, decided before running):
the main reference is torchvision IMAGENET1K_V1 (the classic weights) at 224x224 input; IMAGENET1K_V2 and the native
128x128 input are supplementary variants. Same cached 128x128 images, splits and test order as every other baseline
(scripts/lbp_family_baselines.py caches; Kather-CRC: the five folds of scripts/kather_baselines.py).

Features: global-average-pooled 2048-d output (pool5), L2-normalized, as in the colour-texture literature
(Bello-Cerezo et al. 2019; Alimoussa et al. 2022). Readouts: the paper's standardized 1-NN and shrinkage LDA
(lsqr, Ledoit-Wolf), plus L1 1-NN on the L2-normalized features (the literature's protocol).
Tests: exact McNemar of every Geometry and All joint seed (1-NN) against the reference 1-NN; Kather: pooled over folds.
Output: reports/v13/resnet50/{results.json, preds_<dataset>.npz, kather_preds_by_fold.npz, run.txt}"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home-local/malimoussa/Code/LBP storm idea"); sys.path.insert(0, str(ROOT / "scripts"))
import kather_baselines as KB  # noqa: E402
import lbp_family_baselines as L  # noqa: E402
import summarize_kather as SK  # noqa: E402
import summarize_v11_night as S  # noqa: E402

OUT = ROOT / "reports/v13/resnet50"; OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DS = ["NB", "KTH", "TC13", "TC31", "PAQ", "USP", "TC32", "TC34"]
VARIANTS = {"v1_224": ("IMAGENET1K_V1", 224), "v2_224": ("IMAGENET1K_V2", 224), "v1_128": ("IMAGENET1K_V1", 128)}
MAIN = "v1_224"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
A = json.load(open(ROOT / "reports/v12/numbers.json"))["A"]
LOG = OUT / "run.txt"


def log(s):
    with open(LOG, "a") as f:
        f.write(s + "\n")
    print(s, flush=True)


def model_for(weights):
    m = torchvision.models.resnet50(weights=getattr(torchvision.models.ResNet50_Weights, weights))
    m.fc = torch.nn.Identity()
    return m.eval().to(DEV)


@torch.no_grad()
def features(model, imgs, size, bs=64):
    out = []
    for s in range(0, len(imgs), bs):
        x = torch.as_tensor(imgs[s:s + bs]).permute(0, 3, 1, 2).float().div(255.0)
        if size != x.shape[-1]:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(DEV)
        out.append(F.normalize(model(x), p=2, dim=1).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def l1_nn(xtr, ytr, xte, bs=512):
    a = torch.as_tensor(xtr, dtype=torch.float32); idx = []
    for s in range(0, len(xte), bs):
        idx.append(torch.cdist(torch.as_tensor(xte[s:s + bs], dtype=torch.float32), a, p=1).argmin(1))
    return ytr[torch.cat(idx).numpy()]


def readouts(ftr, ytr, fte):
    sc = StandardScaler().fit(ftr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(ftr), ytr).predict(sc.transform(fte))
    return {"nn": S.nn_preds(ftr, ytr, fte), "lda": lda, "l1nn": l1_nn(ftr, ytr, fte)}


def acc(p, y):
    return round(100 * float(np.mean(p == y)), 2)


def main():
    LOG.write_text("")
    res = {"setup": {"main": MAIN, "variants": {k: list(v) for k, v in VARIANTS.items()}, "params": None, "device": DEV}}
    models = {}
    for name, (w, size) in VARIANTS.items():
        if w not in models:
            models[w] = model_for(w)
    res["setup"]["params"] = int(sum(p.numel() for p in models["IMAGENET1K_V1"].parameters()))
    # extraction time of the main variant on this GPU (batches of 64) and on one CPU thread (single images)
    xtr, ytr, xte, yte = L.load_dataset("TC13")
    t0 = time.time(); features(models["IMAGENET1K_V1"], xtr, 224); torch.cuda.synchronize() if DEV == "cuda" else None
    res["setup"]["gpu_ms_per_image"] = round(1000 * (time.time() - t0) / len(xtr), 2)
    torch.set_num_threads(1); mcpu = model_for("IMAGENET1K_V1").cpu()
    with torch.no_grad():
        xs = torch.as_tensor(xtr[:20]).permute(0, 3, 1, 2).float().div(255.0)
        xs = (F.interpolate(xs, size=(224, 224), mode="bilinear", align_corners=False) - MEAN) / STD
        mcpu(xs[:1]); t0 = time.time()
        for i in range(20):
            mcpu(xs[i:i + 1])
    res["setup"]["cpu1_ms_per_image"] = round(1000 * (time.time() - t0) / 20, 1); torch.set_num_threads(8); del mcpu
    log(f"setup: {res['setup']}")

    for d in DS:
        xtr, ytr, xte, yte = L.load_dataset(d); r = res[d] = {}; preds = {"y_test": yte}
        for name, (w, size) in VARIANTS.items():
            t0 = time.time(); ftr, fte = features(models[w], xtr, size), features(models[w], xte, size)
            p = readouts(ftr, ytr, fte)
            r[name] = {k: acc(v, yte) for k, v in p.items()}; r[name]["seconds"] = round(time.time() - t0, 1)
            for k, v in p.items():
                preds[f"{name}_{k}"] = v
        ref = preds[f"{MAIN}_nn"]; r["tests_vs_main_nn"] = {}
        for cfg in ("geometry", "all_joint"):
            r["tests_vs_main_nn"][cfg] = {}
            for s in sorted(A[d][cfg], key=int):
                run = f"{S.PREFIX[d]}_{cfg}" if s == "42" else f"{S.PREFIX[d]}_{cfg}_s{s}"
                g = S.preds(run); assert np.array_equal(g[1], yte), (d, cfg, s)
                b, c, pv = S.mcnemar(g[0], ref, yte); r["tests_vs_main_nn"][cfg][s] = {"b": int(b), "c": int(c), "p": float(pv)}
        np.savez_compressed(OUT / f"preds_{d}.npz", **preds)
        gm = np.mean([A[d]["geometry"][s]["nn"] for s in A[d]["geometry"]])
        sig = "".join("+" if t["p"] < 0.05 and t["b"] > t["c"] else ("-" if t["p"] < 0.05 else "=") for t in r["tests_vs_main_nn"]["geometry"].values())
        log(f"{d:5s} " + " | ".join(f"{n} nn {v['nn']:.2f} lda {v['lda']:.2f} l1 {v['l1nn']:.2f}" for n, v in r.items() if n in VARIANTS)
            + f" | Geometry mean {gm:.2f}, Geometry vs ResNet-50 (main, 1-NN) per seed {sig}")
        json.dump(res, open(OUT / "results.json", "w"), indent=1)

    # Kather-CRC: five folds, per-fold accuracy, pooled predictions in the order of kather_baselines.fold_lists()
    files, y, folds = KB.fold_lists(); kr = res["Kather"] = {n: {"nn": [], "lda": [], "l1nn": []} for n in VARIANTS}
    pooled = {f"{n}_{k}": np.full(len(y), -1) for n in VARIANTS for k in ("nn", "lda", "l1nn")}; byfold = {}
    for k, (tr, te) in enumerate(folds):
        z = np.load(L.CACHE / f"KatherF{k}.npz"); assert np.array_equal(z["yte"], y[te]), k
        for name, (w, size) in VARIANTS.items():
            ftr, fte = features(models[w], z["xtr"], size), features(models[w], z["xte"], size)
            p = readouts(ftr, z["ytr"], fte)
            for r_, v in p.items():
                kr[name][r_].append(acc(v, z["yte"])); pooled[f"{name}_{r_}"][te] = v; byfold[f"{name}_{r_}_f{k}"] = v
        log(f"Kather fold {k}: " + " | ".join(f"{n} nn {kr[n]['nn'][-1]:.2f} lda {kr[n]['lda'][-1]:.2f}" for n in VARIANTS))
    np.savez_compressed(OUT / "kather_preds_by_fold.npz", **byfold)
    for n in VARIANTS:
        for r_ in ("nn", "lda", "l1nn"):
            v = kr[n][r_]; kr[n][r_] = {"folds": v, "mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2)}
    kr["tests_vs_main"] = {}
    for c in ("fixed", "geometry", "all_joint"):
        fl = SK.flex(c, files, y, folds)
        for r_, idx in (("nn", 2), ("lda", 3)):                   # same readout on both sides
            b, cc, pv = S.mcnemar(fl[idx], pooled[f"{MAIN}_{r_}"], y)
            kr["tests_vs_main"][f"{c}_{r_}"] = {"b": int(b), "c": int(cc), "p": float(pv)}
    log("Kather: " + " | ".join(f"{n} nn {kr[n]['nn']['mean']:.2f}+-{kr[n]['nn']['sd']:.2f} lda {kr[n]['lda']['mean']:.2f}" for n in VARIANTS)
        + f" | tests {kr['tests_vs_main']}")
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
