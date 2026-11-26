#!/usr/bin/env python3
"""Rethink 2026-11-12: the EXISTING selected sets read with an L1 (city-block) 1-NN instead of the Euclidean one.
A transfer check only: no selector is re-run, and the selectors were not designed for L1. Features stay z-scored with
TRAIN statistics, as everywhere in the rethink test bed. Output: l1_eval.npz per replicate and out/l1_readout.txt.

Usage: l1_readout.py            (all replicates, then the summary)"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as DATA  # noqa: E402
import engines as E  # noqa: E402
import run_rethink as RR  # noqa: E402

NS = (5, 10, 20, 40, 60)
NAMES = ("trace", "soft", "cmim", "jmi", "cvg_nn", "gms_nn", "g_tphi", "g_phi")
DEV = E.DEV


def l1_acc(xq, yq, xg, yg, block=256):
    """1-NN accuracy with the L1 distance, accumulated over feature blocks (L1 is additive over features)."""
    D = torch.zeros(xq.shape[0], xg.shape[0], device=DEV)
    for s in range(0, xq.shape[1], block):
        D += torch.cdist(xq[:, s:s + block], xg[:, s:s + block], p=1)
    return float((yg[D.argmin(1)] == yq).float().mean())


def run(cfg, rep):
    R = RR.Rep(cfg, rep)
    f = R.dir / "l1_eval.npz"
    if f.exists():
        return
    orders = R.orders()
    for extra in ("proto.npz", "proto2.npz"):
        if (R.dir / extra).exists():
            z = np.load(R.dir / extra)
            orders.update({k: z[k] for k in z.files if k in NAMES})
    xt = torch.as_tensor(R.xt, dtype=torch.float32, device=DEV); xb = torch.as_tensor(R.xb, dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(R.yt, device=DEV); yb = torch.as_tensor(R.yb, device=DEV)
    out = {"full": np.array(l1_acc(xb, yb, xt, yt))}
    for name in NAMES:
        if name not in orders:
            continue
        o = torch.as_tensor(np.asarray(orders[name], np.int64), device=DEV)
        out[name] = np.array([l1_acc(xb[:, o[:n]], yb, xt[:, o[:n]], yt) if len(o) >= n else np.nan for n in NS])
    np.savez(f, **out)
    print(f"{cfg} r{rep}: L1 full {float(out['full']) * 100:.1f}; at 60: " + ", ".join(f"{k} {v[-1] * 100:.1f}" for k, v in out.items() if k != "full"), flush=True)
    del xt, xb
    E.free()


def summary():
    L = ["The existing selected sets read with an L1 1-NN on B (z-scored features). Transfer check: nothing was selected for L1."]
    cells = {}
    for cfg in DATA.ALL_CONFIGS:
        for p in sorted((RR.OUT / cfg.replace(":", "_")).glob("r*")):
            if (p / "l1_eval.npz").exists() and (p / "eval.npz").exists():
                z, e = np.load(p / "l1_eval.npz"), np.load(p / "eval.npz")
                c = cells.setdefault((cfg, p.name), {})
                c["full"] = float(z["full"]) * 100; c["full_l2"] = float(e["full"][1]) * 100
                for k in z.files:
                    if k != "full":
                        for i, n in enumerate(NS):
                            if np.isfinite(z[k][i]):
                                c[f"{k}|{n}"] = float(z[k][i]) * 100
    cfgs = [c for c in DATA.ALL_CONFIGS if any(k[0] == c for k in cells)]

    def cm(cfg, key):
        v = [c[key] for (cc, _), c in cells.items() if cc == cfg and key in c]
        return np.mean(v) if v else np.nan
    L.append(f"\nL1 1-NN accuracy, mean of the {len(cfgs)} configurations (all features: L1 {np.mean([cm(c, 'full') for c in cfgs]):.1f}, Euclidean {np.mean([cm(c, 'full_l2') for c in cfgs]):.1f})")
    L.append(f"{'':10s} " + " ".join(f"{'n=' + str(n):>6s}" for n in NS))
    for name in NAMES:
        L.append(f"{name:10s} " + " ".join(f"{np.nanmean([cm(c, f'{name}|{n}') for c in cfgs]):6.1f}" for n in NS))

    def paired(a, b, unit):
        per = {}
        for (cfg, _), c in cells.items():
            if a in c and b in c:
                per.setdefault(cfg, []).append(c[a] - c[b])
        if unit == "dataset":
            ds = {}
            for cfg, v in per.items():
                ds.setdefault(cfg.split(":")[0], []).append(np.mean(v))
            per = ds
        m = np.array([np.mean(v) for v in per.values()])
        try:
            pv = wilcoxon(m).pvalue
        except ValueError:
            pv = np.nan
        return f"{m.mean():+6.2f} {int((m > 0.05).sum())}/{int((m < -0.05).sum())}of{len(m)} p={pv:.3f}"
    for unit in ("configuration", "dataset"):
        L.append(f"\npaired differences under the L1 readout, unit = {unit}")
        L.append(f"{'':20s} " + " ".join(f"{'n=' + str(n):>24s}" for n in NS))
        for a, b in (("g_tphi", "trace"), ("g_tphi", "soft"), ("g_tphi", "cmim"), ("g_tphi", "cvg_nn"), ("soft", "trace"), ("cvg_nn", "trace")):
            L.append(f"{a + ' - ' + b:20s} " + " ".join(f"{paired(f'{a}|{n}', f'{b}|{n}', unit):>24s}" for n in NS))
        L.append(f"{'g_tphi@60 - full':20s} {paired('g_tphi|60', 'full', unit)}")
    L.append("\nby family, g_tphi - soft under L1: " + "; ".join(
        f"{fam} " + "/".join(f"{np.mean([cm(c, f'g_tphi|{n}') - cm(c, f'soft|{n}') for c in cs]):+.1f}" for n in NS)
        for fam, cs in (("KTH", [c for c in cfgs if c.startswith("KTH")]), ("Kather", [c for c in cfgs if c.startswith("KATHER")]), ("USPtex", [c for c in cfgs if c.startswith("USP")]),
                        ("numerical", [c for c in cfgs if ":" not in c]))))
    (RR.OUT / "l1_readout.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    for cfg in DATA.ALL_CONFIGS:
        for rep in range(DATA.N_REPS[cfg.split(":")[0]]):
            try:
                run(cfg, rep)
            except Exception as ex:                                  # keep going; report at the end
                print(f"FAILED {cfg} r{rep}: {ex!r}", flush=True)
    summary()
