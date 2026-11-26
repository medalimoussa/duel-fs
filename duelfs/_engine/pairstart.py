#!/usr/bin/env python3
"""v2b (memo 18): v1 with a pair start, for features that carry no signal alone but separate the classes together.

v1 credits a candidate for a partner only when the partner is already selected, so a pure pair (XOR, a correlation
that changes sign between classes) is found only by chance. Synthetic test (synth.py): v1, JM, JMI and CMIM recover
0 % of such pairs, ReliefF 100 %.

Pair start: once, before the search, every feature pair (f, g) is scored by its partner evidence alone (the partner
term of v1, chance level removed, accounts at 0), W(f, g) = mean over class pairs of Phi(0) - Phi(-sqrt(T(f, g)) / 2),
and the L best pairs are kept. At every step the forward search compares the best single candidate (score of v1) with
the best kept pair whose two features are free: pair score = mean over class pairs of the decrease of the pair error
when both are added, with gains g_f + g_g + T(f, g). If half of the pair score beats the best single score, both
features are added (the one with the larger single score first); otherwise the single candidate is added.
Cost of the screen: d class correlations of length d (n d^2) and P d^2 partner terms; run where it fits."""
from __future__ import annotations

import numpy as np
import torch

from . import tourney as T

DEV, F64 = T.DEV, T.F64


def decoy_level(sc, seed=0):
    """Largest pair evidence W on a decoy copy of TRAIN where every feature is shuffled within its class: the class
    means and variances are kept, every dependence between features is destroyed, so any W there is chance."""
    st = sc.st
    rng = np.random.default_rng(seed)
    X = st.X.cpu().numpy().copy()
    y = st.yt.cpu().numpy()
    for c in range(st.C):
        r = np.flatnonzero(y == c)
        for f in range(X.shape[1]):
            X[r, f] = X[rng.permutation(r), f]
    dec = object.__new__(type(sc))
    dec.__dict__.update(sc.__dict__)
    dec.st = T.Stats(X, y, ridge=st.ridge)
    return float(screen(dec, L=1, levels_only=True))


def screen(sc, L=200, block=64, levels_only=False):
    """The L best pairs by partner evidence alone: list of (f, g), and their partner terms (L, P).
    levels_only: return the largest W only."""
    st, sp = sc.st, sc.sp
    d, P = st.d, st.P
    ok = ~st.dead
    best_w = torch.full((0,), -1.0, dtype=F64, device=DEV)
    best_fg = torch.zeros((0, 2), dtype=torch.long, device=DEV)
    pp_all = sc.all
    e0 = T.psi(torch.zeros(1, dtype=F64, device=DEV), sp["sat"], True)
    for g in range(d):
        if not bool(ok[g]):
            continue
        R, w = st.class_corr(g, sp["nu0"])
        W = torch.zeros(d, dtype=F64, device=DEV)
        for pp in sc._chunks(pp_all):
            t = sc._inter(pp, R, w).to(F64)                      # (pairs, d): partner term of every f with partner g
            W += (e0 - T.psi(t, sp["sat"], True)).sum(0)
        W = W / P
        W[: g + 1] = -1.0                                          # each pair once (f > g)
        W[~ok] = -1.0
        k = min(L, int((W > 0).sum()))
        if k == 0:
            continue
        v, f = torch.topk(W, k)
        best_w = torch.cat([best_w, v])
        best_fg = torch.cat([best_fg, torch.stack([f, torch.full_like(f, g)], 1)])
        if len(best_w) > 4 * L:
            v, i = torch.topk(best_w, L)
            best_w, best_fg = v, best_fg[i]
    if len(best_w) > L:
        v, i = torch.topk(best_w, L)
        best_w, best_fg = v, best_fg[i]
    if levels_only:
        return float(best_w.max()) if len(best_w) else 0.0
    sc.pair_w = best_w.cpu().numpy()
    pairs = [(int(f), int(g)) for f, g in best_fg.tolist()]
    Tfg = torch.zeros((len(pairs), P), dtype=F64, device=DEV)
    for g in sorted({g for _, g in pairs}):
        R, w = st.class_corr(g, sp["nu0"])
        rows = [i for i, (_, gg) in enumerate(pairs) if gg == g]
        fs = torch.as_tensor([pairs[i][0] for i in rows], device=DEV)
        for pp in sc._chunks(pp_all):
            Tfg[rows, pp[0]:pp[-1] + 1] = sc._inter(pp, R, w).to(F64)[:, fs].T
    return pairs, Tfg


# ----------------------------------------------------------------------------- fast screen (memo 19, item C)
def _lam(st, nu0):
    """Weight of the pooled correlation in each class correlation, and the chance weights w (as Stats.class_corr)."""
    nu = (st.nc - 1).clamp_min(0)
    lam = (torch.ones_like(nu) if not np.isfinite(nu0) else nu0 / (nu0 + nu).clamp_min(1e-9)) if nu0 > 0 else torch.zeros_like(nu)
    lam = torch.where(nu < 2, torch.ones_like(lam), lam)
    return nu, lam, (1 - lam) ** 2 / nu.clamp_min(1)


def prescreen(st, sp, L1, block=512):
    """The L1 feature pairs (f > g) with the largest closed-form partner evidence before saturation:
    H(f, g) = (1 + rho_bar^2) x variance over the classes of the Fisher z of the class correlations (shrunk as in
    Stats.class_corr). Up to a constant this is the mean over the class pairs of the partner term of v1 for small
    correlation differences, (z_i - z_j)^2 (1 + rho_bar^2), whose chance part does not depend on the pair (f, g).
    Cost: n d^2 for the class correlations, by blocks of rows on the device, nothing of size P d^2."""
    d, C = st.d, st.C
    nu, lam, _ = _lam(st, sp["nu0"])
    X = st.Xc.to(torch.float32)
    yv = st.yt
    rows = [torch.nonzero(yv == c)[:, 0] for c in range(C)]
    vraw = ((st.oh.T @ st.Xc ** 2) / nu.clamp_min(1)[:, None]).to(torch.float32)          # (C, d)
    raw = st.raw.to(torch.float32)
    ok = ~st.dead
    lam32, nu32 = lam.to(torch.float32), nu.clamp_min(1).to(torch.float32)
    best_h = torch.full((0,), -1.0, dtype=torch.float32, device=DEV)
    best_fg = torch.zeros((0, 2), dtype=torch.long, device=DEV)
    col = torch.arange(d, device=DEV)
    for a in range(0, d, block):
        b = min(block, d - a)
        rw = (X[:, a:a + b].T @ X / st.dof) / (raw[a:a + b, None] * raw[None, :]).sqrt().clamp_min(1e-12)       # (b, d)
        S1 = torch.zeros((b, d), dtype=torch.float32, device=DEV)
        S2 = torch.zeros((b, d), dtype=torch.float32, device=DEV)
        for c in range(C):
            Xk = X[rows[c]]
            K = (Xk[:, a:a + b].T @ Xk) / nu32[c]
            den = (vraw[c, a:a + b, None] * vraw[c, None, :]).sqrt()
            r = torch.where(den > 1e-12, K / den.clamp_min(1e-12), rw)
            z = torch.atanh(((1 - lam32[c]) * r + lam32[c] * rw).clamp(-0.999, 0.999))
            S1 += z
            S2 += z * z
        zb = S1 / C
        H = (1 + torch.tanh(zb) ** 2) * (S2 / C - zb * zb)
        g = torch.arange(a, a + b, device=DEV)
        H = torch.where((col[None, :] > g[:, None]) & ok[None, :] & ok[a:a + b, None], H, torch.full_like(H, -1.0))
        k = min(L1, H.numel())
        v, i = torch.topk(H.flatten(), k)
        fg = torch.stack([i % d, g[i // d]], 1)
        best_h, best_fg = torch.cat([best_h, v]), torch.cat([best_fg, fg])
        if len(best_h) > 2 * L1:
            v, i = torch.topk(best_h, L1)
            best_h, best_fg = v, best_fg[i]
    if len(best_h) > L1:
        v, i = torch.topk(best_h, L1)
        best_h, best_fg = v, best_fg[i]
    keep = best_h > 0
    return best_fg[keep]


def pair_terms(sc, fg):
    """Partner term of v1 (Pair._inter, same shrinkage and chance level) for the given feature pairs: (len(fg), P)."""
    st, sp = sc.st, sc.sp
    nu, lam, w = _lam(st, sp["nu0"])
    f, g = fg[:, 0], fg[:, 1]
    out = torch.zeros((len(fg), st.P), dtype=F64, device=DEV)
    for a in range(0, len(fg), 2048):
        ff, gg = f[a:a + 2048], g[a:a + 2048]
        pr = st.Xc[:, ff] * st.Xc[:, gg]                                                  # (n, m)
        k = (st.oh.T @ pr) / nu.clamp_min(1)[:, None]                                     # (C, m)
        vraw = (st.oh.T @ st.Xc[:, torch.cat([ff, gg])] ** 2) / nu.clamp_min(1)[:, None]
        den = (vraw[:, :len(ff)] * vraw[:, len(ff):]).sqrt()
        rw = (pr.sum(0) / st.dof) / (st.raw[ff] * st.raw[gg]).sqrt().clamp_min(1e-12)
        r = torch.where(den > 1e-12, k / den.clamp_min(1e-12), rw[None, :].expand_as(k))
        R = ((1 - lam)[:, None] * r + lam[:, None] * rw[None, :]).clamp(-0.999, 0.999)
        for p0 in range(0, st.P, 4096):
            i, j = st.iu[p0:p0 + 4096], st.ju[p0:p0 + 4096]
            ri, rj = R[i], R[j]
            rb = 0.5 * (ri + rj)
            t = 4 * torch.log1p(-rb ** 2) - 2 * torch.log1p(-ri ** 2) - 2 * torch.log1p(-rj ** 2)
            if sp["ikappa"] > 0:
                t = t - sp["ikappa"] * (1 + rb ** 2) * (w[i] + w[j])[:, None]
            out[a:a + 2048, p0:p0 + 4096] = t.clamp_min(0).T
    return out


def screen_fast(sc, L=200, L1=10000, levels_only=False):
    """screen() with a closed-form pre-screen: the exact pair evidence W is computed only for the L1 pairs with the
    largest H (prescreen). Same output as screen()."""
    st, sp = sc.st, sc.sp
    fg = prescreen(st, sp, L1)
    if len(fg) == 0:
        if levels_only:
            return 0.0
        sc.pair_w = np.zeros(0)
        return [], torch.zeros((0, st.P), dtype=F64, device=DEV)
    e0 = T.psi(torch.zeros(1, dtype=F64, device=DEV), sp["sat"], True)
    Wv = torch.cat([(e0 - T.psi(pair_terms(sc, fg[a:a + 1024]), sp["sat"], True)).mean(1) for a in range(0, len(fg), 1024)])
    pos = Wv > 0
    Wv, fg = Wv[pos], fg[pos]
    if levels_only:
        return float(Wv.max()) if len(Wv) else 0.0
    v, i = torch.topk(Wv, min(L, len(Wv)))
    fg = fg[i]
    sc.pair_w = v.cpu().numpy()
    return [(int(f), int(g)) for f, g in fg.tolist()], pair_terms(sc, fg)


def decoy_level_fast(sc, seed=0, L1=10000):
    """decoy_level() with the fast screen (the same decoy copy: every feature shuffled within its class)."""
    st = sc.st
    rng = np.random.default_rng(seed)
    X = st.X.cpu().numpy().copy()
    y = st.yt.cpu().numpy()
    for c in range(st.C):
        r = np.flatnonzero(y == c)
        for f in range(X.shape[1]):
            X[r, f] = X[rng.permutation(r), f]
    dec = object.__new__(type(sc))
    dec.__dict__.update(sc.__dict__)
    dec.st = T.Stats(X, y, ridge=st.ridge)
    return float(screen_fast(dec, L=1, L1=L1, levels_only=True))


class CVCheck:
    """Cross-validated L1 1-NN accuracy on TRAIN for a few alternatives (group folds, at most 2,500 queries): the
    classifier arbitrates 'pair or two single features'; it never ranks the candidates."""

    def __init__(self, xq, yq, xg, yg, valid):
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)          # noqa: E731
        self.xq, self.xg = f32(xq), f32(xg)
        self.yq, self.yg = torch.as_tensor(np.asarray(yq), device=DEV), torch.as_tensor(np.asarray(yg), device=DEV)
        self.bad = ~torch.as_tensor(np.asarray(valid), device=DEV)
        self.Dist = torch.zeros(self.xq.shape[0], self.xg.shape[0], dtype=torch.float32, device=DEV)

    def correct(self, cols):
        Dm = self.Dist.clone()
        for j in cols:
            Dm += (self.xq[:, j:j + 1] - self.xg[None, :, j]).abs()
        Dm.masked_fill_(self.bad, float("inf"))
        return (self.yg[Dm.argmin(1)] == self.yq).double()

    def acc_with(self, cols):
        return float(self.correct(cols).mean())

    def prefers(self, a, b, z=2.0):
        """True when the alternative a is better than b by a paired test over the queries (z standard errors)."""
        dlt = self.correct(a) - self.correct(b)
        se = float(dlt.std()) / np.sqrt(len(dlt))
        return float(dlt.mean()) > z * max(se, 1e-12)

    def add(self, j):
        self.Dist += (self.xq[:, j:j + 1] - self.xg[None, :, j]).abs()


def screened_pairs(sc, sp, L=200):
    """The pairs the search may start: the screen, then the chance control (pairs above the decoy maximum)."""
    if sp.get("ps_screen", "exact") == "fast":                     # memo 19, item C
        pairs, Tfg = screen_fast(sc, L)
        level = decoy_level_fast(sc)
    else:
        pairs, Tfg = screen(sc, L)
        level = decoy_level(sc)                                    # chance control: keep the pairs above the decoy maximum
    keep = [i for i in range(len(pairs)) if sc.pair_w[i] > level]
    return [pairs[i] for i in keep], (Tfg[keep] if keep else Tfg[:0]), level


def forward_ps(sc, K, sp, L=200, cv=None, pick=None, screened=None):
    """Forward search with pair starts. pick(s, cand, j, t), if given, may replace the single feature j that the
    statistic chose at step t (hybrid3.py, decision 3 of memo 20); screened = screened_pairs(...) computed once."""
    pairs, Tfg, level = screened if screened is not None else screened_pairs(sc, sp, L)
    sc.pair_level, sc.pairs_kept = level, len(pairs)
    taken = set()
    starts = []
    while len(sc.order) < K:
        s = sc.scores()
        cand = np.flatnonzero(np.isfinite(s))
        if cand.size == 0:
            break
        j = T._argmax_low(s[cand], cand)
        best_single = s[j]
        free = [i for i, (f, g) in enumerate(pairs) if f not in taken and g not in taken]
        bp, bi = -np.inf, None
        if free and len(sc.order) + 2 <= K:
            idx = torch.as_tensor(sorted({x for i in free for x in pairs[i]}), device=DEV)
            pos = {int(v): k for k, v in enumerate(idx.tolist())}
            base = T.psi(sc.D, sp["sat"], True)
            G = torch.cat([sc.gains(pp, idx) for pp in sc._chunks(sc.all, len(idx))]).to(F64)   # (P, |idx|)
            for i in free:
                f, g = pairs[i]
                gf, gg = G[:, pos[f]], G[:, pos[g]]
                if sp.get("ps_mode", "cons") == "cons":                # the better own gain only: a redundant pair is not
                    new = T.psi(sc.D + torch.maximum(gf, gg) + Tfg[i], sp["sat"], True)   # counted twice
                else:
                    new = T.psi(sc.D + gf + gg + Tfg[i], sp["sat"], True)
                v = float((base - new).mean())
                if v > bp:
                    bp, bi = v, i
        use_pair = bi is not None and bp / 2 > best_single
        if use_pair and cv is not None:                            # the classifier arbitrates: the pair or the two best singles
            s2 = s.copy()
            s2[j] = -np.inf
            c2 = np.flatnonzero(np.isfinite(s2))
            j2 = T._argmax_low(s2[c2], c2) if c2.size else j
            use_pair = cv.prefers(pairs[bi], (j, j2))
            sc.pair_checks = getattr(sc, "pair_checks", 0) + 1
        if use_pair:
            f, g = pairs[bi]
            first, second = (f, g) if s[f] >= s[g] else (g, f)
            sc.add(first)
            sc.add(second)
            taken.update((f, g))
            starts.append(len(sc.order) - 2)
            if cv is not None:
                cv.add(first)
                cv.add(second)
        else:
            if pick is not None:
                j = int(pick(s, cand, j, len(sc.order)))
            sc.add(j)
            taken.add(j)
            if cv is not None:
                cv.add(j)
    sc.pair_starts = starts
    return [int(j) for j in sc.order[:K]]
