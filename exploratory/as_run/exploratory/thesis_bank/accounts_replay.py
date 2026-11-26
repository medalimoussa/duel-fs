#!/usr/bin/env python3
"""Post-hoc reading of the thesis-bank comparison (PLAN.md, record of 2026-11-26). No selector is run.

For each of the six thesis bundles, from the five stored rankings and the features:
  1. the accounts of DUEL-F replayed along its stored list: the arithmetic of tournament/ref_v1.py, restricted to
     the listed features (the replay is checked against ref_v1 itself on the first features of two bundles);
     reported: the mean modelled pair error J after k features, the number of class pairs whose modelled error is
     still above 1 %, and the test error of the L1 1-NN at the same k (from the stored curve);
  2. the redundancy inside each of the five lists: pairs of listed features with |correlation| >= 0.95 on TRAIN.

Writes exploratory/THESIS_BANK_ACCOUNTS.txt and exploratory/values_thesis_accounts.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0, str(X.parent / "tournament"))
import duel  # noqa: E402  (frozen; zfit and zapply only)
from ref_v1 import ref_select  # noqa: E402  (frozen reference of DUEL-F)

BUNDLES = [("TC13_thesis", "Outex-TC13"), ("NB_thesis", "NewBarkTex"), ("NB2_thesis", "NewBarkTex2"), ("USP_thesis", "USPtex"),
           ("STEX_thesis", "STex"), ("PARQUET_thesis", "Parquet")]
SELECTORS = [("duel_f", "DUEL-F"), ("duel_h", "DUEL-H"), ("trace", "trace-SFS"), ("csfs", "CSFS"), ("soft", "Soft-CSFS")]
SIZES = (1, 2, 5, 10, 20, 40, 60, 120)
OPEN = 0.01                      # a pair is "open" while its modelled error is above 1 %


def replay(x, y, gamma=0.5, ridge=1e-3, nu0=10.0, kappa=1.0):
    """Accounts after 1, 2, ... features when the columns of x are taken in their order (x holds the listed features
    only). Same arithmetic as ref_v1.ref_select, which evaluates every candidate; here only the listed one."""
    n, K = x.shape
    C = int(y.max()) + 1
    oh = np.eye(C)[y]
    nc = oh.sum(0)
    M = oh.T @ x / nc[:, None]
    xc = x - M[y]
    dof = max(n - C, 1)
    raw = (xc ** 2).sum(0) / dof
    sig = raw + ridge
    iu, ju = np.triu_indices(C, 1)
    nu = np.maximum(nc - 1, 0)
    vraw = (oh.T @ xc ** 2) / np.maximum(nu, 1)[:, None]
    lam = nu0 / (nu0 + nu)
    lam[nu < 2] = 1.0
    w = (1 - lam) ** 2 / np.maximum(nu, 1)
    cov = xc.T @ xc / dof
    sh = cov * (1 - gamma)                           # covariances between different features at half strength
    np.fill_diagonal(sh, sig)
    D = np.zeros(len(iu))
    tsum = np.zeros((len(iu), K))
    out = []
    for j in range(K):
        if j == 0:
            g = (M[iu, 0] - M[ju, 0]) ** 2 / sig[0]
        else:
            S = np.arange(j)
            a = np.linalg.solve(sh[np.ix_(S, S)], sh[S, j])
            v = max(sig[j] - sh[S, j] @ a, 1e-12)
            rm = M[:, j] - M[:, S] @ a
            g = (rm[iu] - rm[ju]) ** 2 / v + tsum[:, j] / j
        D = D + g
        out.append(D.copy())
        kc = (oh.T @ (xc * xc[:, [j]])) / np.maximum(nu, 1)[:, None]
        den = np.sqrt(vraw * vraw[:, [j]])
        rw = cov[:, j] / np.maximum(np.sqrt(raw * raw[j]), 1e-12)
        r = np.where(den > 1e-12, kc / np.maximum(den, 1e-12), rw[None, :])
        R = np.clip((1 - lam)[:, None] * r + lam[:, None] * rw[None, :], -0.999, 0.999)
        R[:, j] = 0
        ri, rj = R[iu], R[ju]
        rb = (ri + rj) / 2
        t = 4 * np.log1p(-rb ** 2) - 2 * np.log1p(-ri ** 2) - 2 * np.log1p(-rj ** 2) - kappa * (1 + rb ** 2) * (w[iu] + w[ju])[:, None]
        tsum += np.maximum(t, 0)
    return np.stack(out)


def main():
    V, L = {}, ["POST-HOC READING OF THE THESIS-BANK COMPARISON (exploratory; PLAN.md, record of 2026-11-26). No selector is run.",
                "J = mean modelled pair error of DUEL-F after k features of its stored list (Eq. of the pair error, accounts replayed);",
                f"open = class pairs whose modelled error is above {100 * OPEN:g} %; test error = 100 - accuracy of the L1 1-NN on TEST at k.", ""]
    for b, title in BUNDLES:
        z = np.load(X / "thesis_hb" / "data" / f"{b}.npz")
        y = z["y"].astype(np.int64)
        tr = z["tr_0"]
        R = {s: np.load(X / "thesis_hb" / "results" / b / "r0" / f"{s}.npz") for s, _ in SELECTORS}
        cols = sorted({int(v) for s, _ in SELECTORS for v in R[s]["order"]})
        pos = {c: i for i, c in enumerate(cols)}
        xa = z["X"][:, cols]
        ms = duel.zfit(xa[tr])
        xtr = np.asarray(duel.zapply(xa[tr], ms), np.float64)
        ytr = y[tr]
        C = int(ytr.max()) + 1
        order = [int(v) for v in R["duel_f"]["order"]]
        Dk = replay(xtr[:, [pos[c] for c in order]], ytr)
        err = norm.cdf(-0.5 * np.sqrt(Dk))                      # (K, P): modelled error of every pair after k features
        J, n_open = err.mean(1), (err > OPEN).sum(1)
        closed = int(np.argmax(n_open == 0)) + 1 if (n_open == 0).any() else None
        test_err = 100 - R["duel_f"]["accT"].astype(np.float64) * 100
        check = None
        if b in ("NB_thesis", "NB2_thesis"):                    # the replay against the frozen reference, all candidates
            full = np.asarray(duel.zapply(z["X"][tr], duel.zfit(z["X"][tr])), np.float64)
            S, Dref, _ = ref_select(full, ytr, K=12)
            check = dict(same_list=S == order[:12], max_abs_diff=float(np.abs(Dref - Dk[11]).max()), max_account=float(Dref.max()))
        red = {}
        for s, _ in SELECTORS:
            o = [pos[int(v)] for v in R[s]["order"]]
            red[s] = []
            for k in (40, 120):
                c = np.nan_to_num(np.corrcoef(xtr[:, o[:k]].T))
                np.fill_diagonal(c, 0)
                red[s].append(int((np.abs(c) >= 0.95).sum() // 2))
        V[b] = dict(title=title, n_train=int(len(ytr)), classes=C, pairs=int(C * (C - 1) // 2), per_class=int(len(ytr) // C),
                    J={str(k): float(J[k - 1]) for k in SIZES if k <= len(J)}, open={str(k): int(n_open[k - 1]) for k in SIZES if k <= len(J)},
                    test_error={str(k): float(test_err[k - 1]) for k in SIZES if k <= len(test_err)}, all_closed_after=closed,
                    J_curve=[float(v) for v in J], open_curve=[int(v) for v in n_open], replay_check=check, redundancy=red)
        L.append(f"=== {title}: {len(ytr)} training images, {C} classes ({len(ytr) // C} per class), {C * (C - 1) // 2} class pairs")
        L.append("   k features    " + " ".join(f"{k:>9d}" for k in SIZES))
        L.append("   J (%)         " + " ".join(f"{100 * J[k - 1]:9.2g}" for k in SIZES))
        L.append("   open pairs    " + " ".join(f"{n_open[k - 1]:9d}" for k in SIZES))
        L.append("   test error (%)" + " ".join(f"{test_err[k - 1]:9.2f}" for k in SIZES))
        L.append(f"   no pair open after {closed} features" if closed else "   some pair still open after 120 features")
        if check:
            L.append(f"   replay against tournament/ref_v1.py on the first 12 features: same list {check['same_list']}, "
                     f"largest difference of an account {check['max_abs_diff']:.1e} (largest account {check['max_account']:.1f})")
        L.append("   pairs of listed features with |correlation| >= 0.95 on TRAIN, among the first 40 / the first 120: "
                 + "; ".join(f"{nm} {red[s][0]} / {red[s][1]}" for s, nm in SELECTORS))
        L.append("")
        print("\n".join(L[-9:]), flush=True)
    (X / "values_thesis_accounts.json").write_text(json.dumps(V, indent=1))
    (X / "THESIS_BANK_ACCOUNTS.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
