#!/usr/bin/env python3
"""Unit tests of the tournament engine (run: /usr/bin/python3 -B -m unittest test_tourney -v)."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from duelfs._engine import tourney as T

F64, DEV = T.F64, T.DEV


def toy(n=600, d=30, C=4, seed=0, groups=3, shift=1.0, group_sd=0.0):
    """Gaussian classes with a few informative features, correlated noise and optional group effects."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % C
    g = (np.arange(n) // C) % groups
    A = rng.normal(size=(d, d)) * 0.3 + np.eye(d)
    x = rng.normal(size=(n, d)) @ A
    mu = np.zeros((C, d))
    mu[:, :6] = rng.normal(size=(C, 6)) * shift
    x += mu[y]
    if group_sd:
        x += (rng.normal(size=(groups, C, d)) * group_sd)[g, y]
    x = (x - x.mean(0)) / x.std(0)
    return x, y, g


def spec(**kw):
    return {**T.DEFAULT, **kw}


class TestEngine(unittest.TestCase):
    def test_one_equals_set_with_one_selected_feature(self):
        x, y, g = toy(group_sd=0.5)
        for est, grouped in (("plug", False), ("unb", False), ("unb", True)):
            st = T.Stats(x, y, fold=g, grouped=grouped)
            a = T.Pair(st, spec(cond="set", est=est))
            b = T.Pair(st, spec(cond="min1", est=est))
            a.add(3)
            b.add(3)
            ga, gb = a.gains(a.all), b.gains(b.all)
            keep = torch.ones(st.d, dtype=torch.bool, device=DEV)
            keep[3] = False
            self.assertLess(float((ga - gb)[:, keep].abs().max()), 1e-4, (est, grouped))

    def test_chain_rule_gives_the_mahalanobis_distance(self):
        x, y, g = toy()
        st = T.Stats(x, y)
        p = T.Pair(st, spec(cond="set"))
        S = [0, 7, 2, 19, 11]
        for j in S:
            p.add(j)
        Xc = st.Xc.cpu().numpy()
        W = Xc[:, S].T @ Xc[:, S] / st.dof + st.ridge * np.eye(len(S))
        M = st.M.cpu().numpy()
        iu, ju = st.iu.cpu().numpy(), st.ju.cpu().numpy()
        dl = M[iu][:, S] - M[ju][:, S]
        ref = np.einsum("pk,kl,pl->p", dl, np.linalg.inv(W), dl)
        np.testing.assert_allclose(p.D.cpu().numpy(), ref, rtol=1e-8)

    def test_removal_closed_forms(self):
        x, y, g = toy(group_sd=0.5)
        for kw, grouped in ((dict(cond="set"), False), (dict(cond="set", est="unb"), False), (dict(cond="set", est="unb"), True),
                            (dict(cond="alone"), False), (dict(cond="set", agg="class"), False), (dict(cond="set", q=2.0), False)):
            st = T.Stats(x, y, fold=g, grouped=grouped)
            p = T.Pair(st, spec(**kw))
            S = [0, 7, 2, 19, 11, 4]
            p.reset(S)
            jw = p.J_without()
            q = T.Pair(st, spec(**kw))
            for r in range(len(S)):
                q.reset([s for t, s in enumerate(S) if t != r])
                self.assertAlmostEqual(jw[r], q.J(), places=9, msg=str((kw, grouped, r)))

    def test_unbiased_gains_average_zero_without_class_effect(self):
        rng = np.random.default_rng(1)
        n, d, C = 240, 400, 4
        y = np.arange(n) % C
        g = (np.arange(n) // C) % 4
        x = rng.normal(size=(n, d)) + (rng.normal(size=(4, C, d)) * 0.5)[g, y]          # group effects, no class effect
        x = (x - x.mean(0)) / x.std(0)
        plug = T.Pair(T.Stats(x, y), spec(cond="alone")).gains(torch.arange(6, device=DEV)).mean()
        cross = T.Pair(T.Stats(x, y, fold=g, grouped=True), spec(cond="alone", est="unb")).gains(torch.arange(6, device=DEV)).mean()
        self.assertGreater(float(plug), 0.05)                       # the group effects pass for class differences
        self.assertLess(abs(float(cross)), 0.02)
        x2 = rng.normal(size=(n, d))
        x2 = (x2 - x2.mean(0)) / x2.std(0)
        ana = T.Pair(T.Stats(x2, y), spec(cond="alone", est="unb")).gains(torch.arange(6, device=DEV)).mean()
        self.assertLess(abs(float(ana)), 0.005)

    def test_het_matches_the_bhattacharyya_distance(self):
        rng = np.random.default_rng(2)
        n, C = 900, 3
        y = np.arange(n) % C
        x = rng.normal(size=(n, 5))
        x[y == 1, 0] *= 2.0                                           # class variance
        x[y == 2, 1] += 0.8 * x[y == 2, 2]                            # class correlation
        x[y == 0, 3] += 0.7
        x = (x - x.mean(0)) / x.std(0)
        st = T.Stats(x, y)
        p = T.Pair(st, spec(view="het", cond="min1"))
        V, K = st.het(), st.het_col(2, (st.Xc.T @ st.Xc[:, 2]) / st.dof)
        M = st.M.cpu().numpy()
        ctx = p._one_ctx(2)
        got = p._one(p.all, ctx).cpu().numpy()
        alone = p._alone(p.all, None).cpu().numpy()
        iu, ju = st.iu.cpu().numpy(), st.ju.cpu().numpy()

        def bhat8(mi, mj, Si, Sj):
            Sb = 0.5 * (Si + Sj)
            dm = mi - mj
            return float(dm @ np.linalg.solve(Sb, dm) + 4 * np.log(np.linalg.det(Sb) / np.sqrt(np.linalg.det(Si) * np.linalg.det(Sj))))

        Vn, Kn = V.cpu().numpy(), K.cpu().numpy()
        for pi, (i, j) in enumerate(zip(iu, ju)):
            for f in (0, 1, 3, 4):
                cov = lambda c: np.array([[Vn[c, 2], Kn[c, f]], [Kn[c, f], Vn[c, f]]])           # noqa: E731
                joint = bhat8(M[[i]][:, [2, f]][0], M[[j]][:, [2, f]][0], cov(i), cov(j))
                one = bhat8(M[i, [2]], M[j, [2]], Vn[i, 2].reshape(1, 1), Vn[j, 2].reshape(1, 1))
                self.assertAlmostEqual(got[pi, f], joint - one, places=8)
                self.assertAlmostEqual(alone[pi, f], bhat8(M[i, [f]], M[j, [f]], Vn[i, f].reshape(1, 1), Vn[j, f].reshape(1, 1)), places=8)

    def test_het_finds_a_class_dependent_correlation(self):
        rng = np.random.default_rng(3)
        n, d = 1200, 60
        y = np.arange(n) % 2
        sgn = np.where(y == 0, 1.0, -1.0)
        x = rng.normal(size=(n, d))
        x[:, 5] += 0.45 * sgn                                         # ordinary feature
        x[:, 20] += 0.2 * sgn                                         # weak feature whose partner is 21
        x[:, 21] = 0.75 * sgn * x[:, 20] + rng.normal(size=n) * 0.66   # 21: same class means, opposite class correlations with 20
        x = (x - x.mean(0)) / x.std(0)
        st = T.Stats(x, y)
        for cond in ("mean1", "mm1"):
            het = T.Pair(st, spec(view="het", cond=cond))
            o = T.forward(het, 3, het.sp)
            self.assertEqual(set(o), {5, 20, 21}, (cond, o))
        het = T.Pair(st, spec(view="het", cond="min1"))               # min over the selected features cannot see a partner
        self.assertNotIn(21, T.forward(het, 3, het.sp))
        lin = T.Pair(st, spec(cond="set"))                            # class means alone cannot see it either
        self.assertNotIn(21, T.forward(lin, 3, lin.sp))

    def test_eb_prior_weight(self):
        rng = np.random.default_rng(4)
        n, d, C = 3000, 300, 6
        y = np.arange(n) % C
        x = rng.normal(size=(n, d))
        st = T.Stats(x, y)
        st.het("eb")
        self.assertGreater(st.nu0, 300)                               # equal variances: strong shrinkage
        x2 = x * np.exp(rng.normal(size=(C, d)) * 0.5)[y]
        st2 = T.Stats(x2, y)
        st2.het("eb")
        self.assertLess(st2.nu0, 20)                                  # unequal variances: weak shrinkage

    def test_floating_search(self):
        x, y, g = toy(n=400, d=25, C=5, seed=5)
        st = T.Stats(x, y)
        fw = T.Pair(st, spec(cond="set"))
        o = T.forward(fw, 12, fw.sp)
        jf = {}
        chk = T.Pair(st, spec(cond="set"))
        for k in range(1, 13):
            chk.reset(o[:k])
            jf[k] = chk.J()
        for mode in ("sffs", "lr"):
            best = T.floating(T.Pair(st, spec(cond="set")), 12, mode, 3, 1)
            self.assertEqual(sorted(best), list(range(1, 13)) if mode == "sffs" else sorted(best))
            for k, (j, S) in best.items():
                self.assertEqual(len(set(S)), k)
                chk.reset(S)
                self.assertAlmostEqual(chk.J(), j, places=10)
                if mode == "sffs":
                    self.assertLessEqual(j, jf[k] + 1e-9)             # never worse than plain forward at the same size

    def test_forward_cluster_cap_and_tolerance(self):
        x, y, g = toy(n=400, d=20, C=3, seed=6)
        x = np.hstack([x, x[:, :6] + np.random.default_rng(0).normal(size=(400, 6)) * 0.05])   # near-duplicates of 0..5
        x = (x - x.mean(0)) / x.std(0)
        st = T.Stats(x, y)
        absc = T.fsb.abs_corr(x)
        lab = T.fsb.leader_clusters(absc, 0.95)
        sp = spec(cond="alone", clus=(0.95, 1))
        o = T.forward(T.Pair(st, sp), 10, sp, x=x, absc=absc, lab=lab)
        self.assertEqual(len({lab[j] for j in o}), len(o))
        sp = spec(cond="alone", tol=0.2)
        pr = T.Pair(st, sp)
        o = T.forward(pr, 10, sp, x=x, res=pr.res)
        for a in range(6):
            self.assertFalse(a in o and a + 20 in o, o)


    def test_neighbour_conditioning_limits(self):
        x, y, g = toy(group_sd=0.3)
        st = T.Stats(x, y, fold=g, grouped=True)
        S = [0, 7, 2, 19, 11]
        full = T.Pair(st, spec(cond="set", est="unb"))
        full.reset(S)
        nn = T.Pair(st, spec(cond="set", est="unb", nn=5))          # as many neighbours as selected features: the whole set
        nn.reset(S)
        np.testing.assert_allclose(nn.gains(nn.all).cpu().numpy(), full.gains(full.all).cpu().numpy(), rtol=1e-6, atol=1e-9)
        one = T.Pair(st, spec(cond="set", nn=1))                    # one neighbour: the most correlated selected feature
        one.reset(S)
        got = one.gains(one.all).cpu().numpy()
        f = 23
        Cs = torch.stack([one.res.col(j) for j in S])
        s = S[int(torch.argmax(Cs[:, f].abs() / st.sig[torch.tensor(S, device=DEV)].sqrt()))]
        ref = T.Pair(st, spec(cond="min1"))
        want = ref._one(ref.all, ref._one_ctx(s)).cpu().numpy()
        np.testing.assert_allclose(got[:, f], want[:, f], rtol=1e-6, atol=1e-9)


    def test_partner_term(self):
        rng = np.random.default_rng(7)
        n, d = 1600, 40
        y = np.arange(n) % 2
        sgn = np.where(y == 0, 1.0, -1.0)
        x = rng.normal(size=(n, d))
        x[:, 5] += 0.45 * sgn
        x[:, 20] += 0.2 * sgn
        x[:, 21] = 0.6 * sgn * x[:, 20] + rng.normal(size=n) * 0.8      # opposite class correlations with feature 20
        x[y == 1, 30] *= 2.0                                           # class variance only: no evidence for the partner term
        x = (x - x.mean(0)) / x.std(0)
        st = T.Stats(x, y)
        R, w = st.class_corr(20, 0.0)
        r = [np.corrcoef(x[y == c, 20], x[y == c, 21])[0, 1] for c in (0, 1)]
        np.testing.assert_allclose(R[:, 21].cpu().numpy(), r, atol=1e-9)
        pr = T.Pair(st, spec(cond="min1", inter="max", ikappa=0.0, nu0=0.0))
        pr.add(20)
        got = pr.runI[0].cpu().numpy()
        rb = np.mean(r)
        self.assertAlmostEqual(got[21], 4 * np.log(1 - rb ** 2) - 2 * np.log(1 - r[0] ** 2) - 2 * np.log(1 - r[1] ** 2), places=5)
        for cond in ("min1", "set", "alone"):
            sp = spec(cond=cond, inter="max")
            o = T.forward(T.Pair(st, sp), 3, sp)
            self.assertEqual(set(o), {5, 20, 21}, (cond, o))
            self.assertNotIn(21, T.forward(T.Pair(st, spec(cond=cond)), 3, spec(cond=cond)))
        null = T.Pair(st, spec(cond="min1", inter="max"))
        null.add(5)
        self.assertLess(float((null.runI[0] > 0).float().mean()), 0.45)   # most null features get no partner credit


    def test_analytic_shrinkage_intensity(self):
        rng = np.random.default_rng(8)
        y = np.arange(400) % 4
        x = rng.normal(size=(400, 300))                                   # no correlation at all: shrink fully
        self.assertGreater(T.Stats(x, y).lw(), 0.9)
        z = rng.normal(size=(4000, 6)) @ rng.normal(size=(6, 30)) + 0.3 * rng.normal(size=(4000, 30))
        st = T.Stats(z, np.arange(4000) % 4)                              # strong correlations, many rows: hardly any shrinkage
        self.assertLess(st.lw(), 0.02)
        xs = (st.Xc / st.raw.sqrt()).cpu().numpy()                        # brute force on the 30 x 30 matrix
        n = st.dof
        w = xs[:, :, None] * xs[:, None, :]
        wb = w.sum(0) / n
        off = ~np.eye(30, dtype=bool)
        num = (n / (n - 1) ** 3 * ((w - wb) ** 2).sum(0))[off].sum()
        den = ((n / (n - 1) * wb) ** 2)[off].sum()
        self.assertAlmostEqual(st.lw(), num / den, places=6)


    def test_generic_removal_by_replay(self):
        x, y, g = toy(group_sd=0.3)
        st = T.Stats(x, y, fold=g, grouped=True)
        S = [0, 7, 2, 19, 11, 4]
        for kw in (dict(cond="min1"), dict(cond="set", gamma=0.5, inter="max"), dict(cond="mm1", est="unb"), dict(cond="set", gamma="lw", inter="max")):
            p = T.Pair(st, spec(**kw))
            p.reset(S)
            jw = p.J_without()
            q = T.Pair(st, spec(**kw))
            for r in range(len(S)):
                q.reset([s for t, s in enumerate(S) if t != r])
                self.assertAlmostEqual(jw[r], q.J(), places=6, msg=str((kw, r)))      # the running states are kept in float32
        closed = T.Pair(st, spec(cond="set", gamma=0.5))               # the replay agrees with the closed form
        closed.reset(S)
        mini = T.Pair(st.sub(S), spec(cond="set", gamma=0.5))
        for r in range(len(S)):
            mini.reset([t for t in range(len(S)) if t != r])
            self.assertAlmostEqual(closed.J_without()[r], mini.J(), places=9)
        best = T.floating(T.Pair(st, spec(cond="set", gamma=0.5, inter="max")), 8, "sffs")
        self.assertEqual(sorted(best), list(range(1, 9)))


    def test_fast_removal_with_partner_term(self):
        x, y, g = toy(group_sd=0.3)
        st = T.Stats(x, y)
        S = [0, 7, 2, 19, 11, 4, 23]
        for kw in (dict(cond="set", gamma=0.5, inter="mean"), dict(cond="set", inter="sum", ikappa=0.0), dict(cond="set", gamma=0.25, inter="mean", nu0=0.0)):
            p = T.Pair(st, spec(**kw))
            p.reset(S)
            jw = p.J_without()
            q = T.Pair(st, spec(**kw))
            for r in range(len(S)):
                q.reset([s for t, s in enumerate(S) if t != r])
                self.assertAlmostEqual(jw[r], q.J(), places=6, msg=str((kw, r)))


    def test_incremental_removal_equals_replay(self):
        x, y, g = toy(n=500, d=40, C=5, seed=9)
        st = T.Stats(x, y)
        kw = dict(cond="set", gamma=0.5, inter="mean")
        p = T.Pair(st, spec(**kw))
        S = [0, 7, 2, 19, 11, 4, 23, 30]
        p.reset(S)
        p.J_without()
        p.remove(3)
        q = T.Pair(st, spec(**kw))
        q.reset([s for t, s in enumerate(S) if t != 3])
        self.assertEqual(p.order, q.order)
        self.assertAlmostEqual(p.J(), q.J(), places=6)
        a, b = p.scores(), q.scores()
        ok = np.isfinite(b)
        np.testing.assert_allclose(a[ok], b[ok], rtol=2e-4, atol=1e-8)
        self.assertEqual(int(np.argmax(a)), int(np.argmax(b)))


    def test_floating_search_always_delivers_every_size(self):
        x, y, g = toy(n=400, d=25, C=5, seed=5)
        st = T.Stats(x, y)
        best = T.floating(T.Pair(st, spec(cond="set", gamma=0.5, inter="mean")), 12, "sffs", max_steps=5)
        self.assertEqual(sorted(best), list(range(1, 13)))
        for k, (j, S) in best.items():
            self.assertEqual(len(set(S)), k)


    # ------------------------------------------------------------------ v1 (frozen 2026-11-14)
    def _v1(self, x, y, K):
        sp = spec(**T.V1)
        return T.forward(T.Pair(T.Stats(x, y), sp), K, sp)

    def test_v1_equals_the_numpy_reference(self):
        """The engine (variant v1) and the 60-line numpy reference written from the text give the same ordered list."""
        from duelfs._engine.ref_v1 import ref_select
        rng = np.random.default_rng(3)
        x, y, _ = toy(n=480, d=40, C=4, seed=5, shift=0.7)
        s = np.where(y % 2 == 0, 1.0, -1.0)                      # feature 20: a strong class-mean signal; feature 21: no
        x[:, 20] = rng.normal(size=len(y)) + 2.0 * (y == 0)      # mean signal, but a correlation with feature 20 whose
        x[:, 21] = 0.8 * s * (x[:, 20] - 2.0 * (y == 0)) + 0.6 * rng.normal(size=len(y))   # sign depends on the class
        x = (x - x.mean(0)) / x.std(0)
        ref, D, _ = ref_select(x, y, K=25)
        self.assertEqual(self._v1(x, y, 25), ref)
        self.assertIn(20, ref[:6])
        self.assertIn(21, ref[:12])                              # found through its partner, although it has no mean signal
        sp = spec(gamma=0.5)                                     # the same rule without the partner term does not find it
        self.assertNotIn(21, T.forward(T.Pair(T.Stats(x, y), sp), 12, sp))

    def test_edc_equals_the_numpy_reference(self):
        """Memo 19, item A: the engine (v1_edc, edc_np) and the numpy reference give the same ordered list, and the
        accounts equal the direct formula N^2 / Q on the selected set (without the partner term)."""
        from duelfs._engine.ref_edc import ref_select_edc
        rng = np.random.default_rng(3)
        x, y, _ = toy(n=480, d=40, C=4, seed=5, shift=0.7)
        s = np.where(y % 2 == 0, 1.0, -1.0)
        x[:, 20] = rng.normal(size=len(y)) + 2.0 * (y == 0)
        x[:, 21] = 0.8 * s * (x[:, 20] - 2.0 * (y == 0)) + 0.6 * rng.normal(size=len(y))
        x = (x - x.mean(0)) / x.std(0)
        for name, partner in (("v1_edc", True), ("edc_np", False)):
            ref, D = ref_select_edc(x, y, K=25, partner=partner)
            sp = T.V[name]
            sc = T.Pair(T.Stats(x, y), sp)
            self.assertEqual(T.forward(sc, 25, sp), ref, name)
            np.testing.assert_allclose(sc.D.cpu().numpy(), D, rtol=1e-8, atol=1e-10)
        st = T.Stats(x, y)                                       # direct formula on the selected set
        S = ref[:10]
        M = st.M.cpu().numpy()
        Sig = (st.Xc.T @ st.Xc).cpu().numpy() / st.dof
        np.fill_diagonal(Sig, st.sig.cpu().numpy())
        iu, ju = np.triu_indices(st.C, 1)
        dl = M[iu][:, S] - M[ju][:, S]
        direct = (dl ** 2).sum(1) ** 2 / np.einsum("pi,ij,pj->p", dl, Sig[np.ix_(S, S)], dl)
        sc = T.Pair(st, T.V["edc_np"])
        for j in S:
            sc.add(j)
        np.testing.assert_allclose(sc.D.cpu().numpy(), direct, rtol=1e-8)

    def test_edc_three_cases_of_memo_19(self):
        """A copy of a selected feature and a signal-free feature correlated 0.9 with it get (almost) no credit;
        an independent feature gets its full credit (two classes, one selected feature s)."""
        rng = np.random.default_rng(0)
        n = 4000
        y = np.arange(n) % 2
        s = rng.normal(size=n) + 1.0 * y
        e = s - 1.0 * y
        x = np.stack([s, s + 0.01 * rng.normal(size=n),                       # 0: s, 1: copy of s
                      0.9 * e + np.sqrt(1 - 0.81) * rng.normal(size=n),        # 2: no class difference, rho 0.9 with s
                      rng.normal(size=n) + 1.0 * y], 1)                         # 3: independent, own difference
        x = (x - x.mean(0)) / x.std(0)
        st = T.Stats(x, y)
        sc = T.Pair(st, T.V["edc_np"])
        sc.add(0)
        g = sc.gains(sc.all)[0].cpu().numpy()
        alone = sc._alone(sc.all, None)[0].cpu().numpy()
        self.assertLess(abs(g[1]), 0.02 * alone[0])
        self.assertLess(abs(g[2]), 0.02 * alone[0])
        self.assertGreater(g[3], 0.9 * alone[3])

    def test_fast_pair_screen_equals_the_exact_screen(self):
        """Memo 19, item C: the closed-form pre-screen + exact scores on the best pairs give the pairs, the scores, the
        partner terms and the decoy level of the exact screen (toy data with a planted correlation-sign pair)."""
        from duelfs._engine import pairstart as PS
        rng = np.random.default_rng(1)
        x, y, _ = toy(n=600, d=40, C=4, seed=3, shift=0.5)
        z = rng.normal(size=(len(y), 2))
        r = np.where(y % 2 == 0, 0.8, -0.8)
        x[:, 7], x[:, 30] = z[:, 0], r * z[:, 0] + np.sqrt(1 - r ** 2) * z[:, 1]
        x = (x - x.mean(0)) / x.std(0)
        sp = T.V["v1"]
        sc = T.Pair(T.Stats(x, y), sp)
        pe, te = PS.screen(sc, 50)
        we = sc.pair_w.copy()
        pf, tf = PS.screen_fast(sc, 50, L1=400)
        wf = sc.pair_w.copy()
        self.assertEqual(pe, pf)
        self.assertEqual(pe[0], (30, 7))                         # the planted pair is the best one
        np.testing.assert_allclose(we, wf, rtol=1e-6)
        np.testing.assert_allclose(te.cpu().numpy(), tf.cpu().numpy(), rtol=1e-5, atol=1e-7)
        self.assertAlmostEqual(PS.decoy_level(sc), PS.decoy_level_fast(sc, L1=400), places=6)

    def test_v1_when_every_class_pair_is_separated(self):
        """Small, well separated data: every account passes DSAT early. v1 keeps ranking exactly (as the reference);
        the tournament rule (skip='abs') completes the list in index order, which is what the review of memo 16 found."""
        from duelfs._engine.ref_v1 import ref_select
        x, y, _ = toy(n=45, d=30, C=3, seed=2, shift=9.0)
        ref, D, _ = ref_select(x, y, K=24)
        self.assertGreater(float(D.min()), T.DSAT)               # all pairs are beyond the old threshold
        self.assertEqual(self._v1(x, y, 24), ref)
        sp = spec(gamma=0.5, inter="mean")
        old = T.forward(T.Pair(T.Stats(x, y), sp), 24, sp)
        k = next(i for i, (a, b) in enumerate(zip(old, ref)) if a != b)
        rest = [j for j in range(30) if j not in old[:k]]
        tail = old[k:]
        self.assertTrue(any(tail[i:] == rest[:len(tail) - i] for i in range(len(tail) - 2)))   # the tail is 0, 1, 2, ...

    def test_v1_does_not_read_the_test_parts(self):
        """Parts A and B destroyed in memory: the selection of v1 on a real replicate does not change."""
        try:
            ctx = T.Ctx("madelon", 0)
        except Exception as ex:                                  # data not on this machine
            self.skipTest(repr(ex))
        a = T.select(ctx, T.V["v1"])
        R = ctx.R
        R.xa, R.xb = np.full_like(R.xa, np.nan), np.full_like(R.xb, np.nan)
        R.ya, R.yb = np.zeros_like(R.ya), np.zeros_like(R.yb)
        ctx._st.clear()
        self.assertEqual(T.select(ctx, T.V["v1"]), a)


    # ------------------------------------------------------------------ competitor: Jeffries-Matusita (jm.py)
    def test_jm_class_engine(self):
        from duelfs._engine import jm
        x, y, _ = toy(n=300, d=25, C=4, seed=7, shift=0.6)
        for g in (0.0, 0.5):                     # one pooled matrix: the same list as the pair engine with the JM saturation
            sp = spec(score="jmc", mix=1.0, gamma=g, sat="jm")
            sp2 = spec(sat="jm", gamma=g, skip="rel")
            self.assertEqual(T.forward(jm.JMClass(x, y, sp), 15, sp), T.forward(T.Pair(T.Stats(x, y), sp2), 15, sp2))
        for mix, g in ((0.5, 0.3), (0.0, 0.0)):  # class matrices: the accounts are 8 x the Bhattacharyya distance of the set
            sp = spec(score="jmc", mix=mix, gamma=g, sat="jm")
            sc = jm.JMClass(x, y, sp)
            S = T.forward(sc, 10, sp)
            np.testing.assert_allclose(sc.D.cpu().numpy(), jm.bhattacharyya_direct(x, y, S, mix, g), rtol=1e-7, atol=1e-7)
        x2, y2, _ = toy(n=60, d=12, C=3, seed=8, shift=0.8)        # a class with one row uses the pooled matrix
        y2[0] = 3
        sp = spec(score="jmc", mix=0.25, gamma=0.0, sat="jm")
        sc = jm.JMClass(x2, y2, sp)
        S = T.forward(sc, 6, sp)
        np.testing.assert_allclose(sc.D.cpu().numpy(), jm.bhattacharyya_direct(x2, y2, S, 0.25, 0.0), rtol=1e-7, atol=1e-7)


    # ------------------------------------------------------------------ v2a (hybrid.py)
    def test_v2a_pair_confusion(self):
        from duelfs._engine import hybrid
        x, y, g = toy(n=240, d=20, C=4, seed=11, shift=0.7)
        fold = g % 3
        valid = fold[:, None] != fold[None, :]
        sp = spec(**T.V1, score="paircv")
        sc = hybrid.PairCV(T.Stats(x, y), sp, x, y, x, y, valid)
        ref = T.Pair(T.Stats(x, y), spec(**T.V1))
        self.assertEqual(int(np.argmax(sc.scores())), int(np.argmax(ref.scores())))   # empty set: all accounts are 0 in both
        for j in (3, 0, 5):
            sc.add(j)
        S = [3, 0, 5]                                     # brute force: pairwise 1-NN confusion on the 3 features, other folds
        Dm = np.abs(x[:, None, S] - x[None, :, S]).sum(2)
        Dm[~valid] = np.inf
        C = 4
        mins = np.stack([Dm[:, y == c].min(1) for c in range(C)], 1)
        cnt = np.zeros((C, C))
        for i in range(len(y)):
            for c in range(C):
                if c != y[i]:
                    cnt[y[i], c] += float(mins[i, c] < mins[i, y[i]]) + 0.5 * float(mins[i, c] == mins[i, y[i]])
        iu, ju = np.triu_indices(C, 1)
        nq = np.bincount(y, minlength=C)
        e = (cnt[iu, ju] + cnt[ju, iu] + 0.5) / (nq[iu] + nq[ju] + 1)
        z = np.clip(1 - e, 0.5, 1 - 1e-12)
        from scipy.stats import norm
        np.testing.assert_allclose(sc.D.cpu().numpy(), (2 * norm.ppf(z)) ** 2, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(sc.cv_acc[-1], float((mins.argmin(1) == y).mean()), places=6)

    def test_hybrid_ladder_of_memo_20(self):
        """Decision 3 of memo 20: with m = 1 (or a pick that keeps DUEL's choice, or a reused screen) the hybrid is DUEL;
        the batched accuracies equal the CV check; with m = 3 every single pick is the most accurate of DUEL's 3 best
        candidates; the pool wrapper takes the most accurate pool feature at each step (brute force)."""
        from duelfs._engine import hybrid3 as H
        from duelfs._engine import pairstart as PS
        rng = np.random.default_rng(1)
        x, y, g = toy(n=360, d=40, C=4, seed=3, shift=0.5)
        z = rng.normal(size=(len(y), 2))
        r = np.where(y % 2 == 0, 0.8, -0.8)
        x[:, 7], x[:, 30] = z[:, 0], r * z[:, 0] + np.sqrt(1 - r ** 2) * z[:, 1]
        x = (x - x.mean(0)) / x.std(0)
        fold = g % 3
        valid = fold[:, None] != fold[None, :]
        sp = {**T.V["v2c_fast"], "ps_screen": "exact"}
        new = lambda: (T.Pair(T.Stats(x, y), sp), PS.CVCheck(x, y, x, y, valid))     # noqa: E731
        sc, cv = new()
        ref = PS.forward_ps(sc, 15, sp, cv=cv)
        sc, cv = new()
        scr = PS.screened_pairs(sc, sp)
        self.assertEqual(PS.forward_ps(sc, 15, sp, cv=cv, pick=H.pick_fn(cv, 1), screened=scr), ref)
        sc, cv = new()
        cols = [3, 7, 30, 11]
        cv.add(5)
        np.testing.assert_array_equal(H.acc_many(cv, cols, max_bytes=1e5).cpu().numpy(),
                                      np.stack([cv.correct([c]).cpu().numpy() for c in cols]))
        sc, cv = new()
        seen = []

        def spy(s, cand, j, t):
            top = cand[np.lexsort((cand, -s[cand]))[:3]]
            self.assertEqual(int(top[0]), j)
            acc = [cv.acc_with([int(c)]) for c in top]
            k = H.pick_fn(cv, 3)(s, cand, j, t)
            self.assertEqual(k, int(top[int(np.argmax(acc))]))
            seen.append(k)
            return k
        o = PS.forward_ps(sc, 12, sp, cv=cv, pick=spy, screened=scr)
        self.assertEqual(len(o), 12)
        self.assertTrue(set(seen) <= set(o))
        cv = PS.CVCheck(x, y, x, y, valid)
        pool = ref[:10]
        w = H.wrapper_pool(cv, pool)
        self.assertEqual(sorted(w), sorted(pool))
        acc0 = [PS.CVCheck(x, y, x, y, valid).acc_with([c]) for c in pool]
        self.assertEqual(w[0], pool[int(np.argmax(acc0))])
        cv2 = PS.CVCheck(x, y, x, y, valid)
        cv2.add(w[0])
        acc1 = [cv2.acc_with([c]) if c != w[0] else -1.0 for c in pool]
        self.assertEqual(w[1], pool[int(np.argmax(acc1))])

    def test_frozen_duel_reproduces_development_lists(self):
        """Memo 22: the frozen entry point duel.py gives the stored development results. DUEL-H: the 120-feature list,
        its CV curve and the size kept (duel120.npz); DUEL-F: the stored v1 list (v1.npz)."""
        from duelfs._engine import duel
        try:
            R = T.RR.Rep("madelon", 0)
            d = T.OUT / "madelon" / "r0"
            z, v1 = np.load(d / "duel120.npz"), np.load(d / "v1.npz")
        except Exception as ex:                                   # data or stored results not on this machine
            self.skipTest(f"development data unavailable: {ex!r}")
        h = duel.select_hybrid(R.xt, R.yt, R.fold_g, q=R.q)
        self.assertEqual(h["order"], [int(v) for v in z["order"]])
        np.testing.assert_allclose(h["cv"], z["cv"], atol=1e-7)
        self.assertEqual(h["k"], duel.size_b1(z["cv"], int(z["nq"])))
        self.assertEqual(h["subset"], h["order"][:h["k"]])
        ref = [int(v) for v in v1["sets"][4] if v >= 0]
        self.assertEqual(duel.rank_filter(R.xt, R.yt, K=len(ref)), ref)

    def test_fast_cv_accuracy_is_exact(self):
        """hybrid3.acc_many_fast (L nearest rows + full fallback) equals acc_many, also with many tied distances."""
        from duelfs._engine import hybrid3 as H
        from duelfs._engine import pairstart as PS
        x, y, g = toy(n=900, d=25, C=5, seed=4, shift=0.6)
        xr = np.round(x * 2) / 2                                  # coarse values: many exact ties
        fold = g % 3
        valid = fold[:, None] != fold[None, :]
        for X in (x, xr):
            cv = PS.CVCheck(X[:500], y[:500], X, y, valid[:500])
            for step, j in enumerate((3, 11, 0)):
                cols = [c for c in range(25) if c not in (3, 11, 0)[:step]]
                np.testing.assert_array_equal(H.acc_many_fast(cv, cols, L=16).cpu().numpy(),
                                              H.acc_many(cv, cols).cpu().numpy())
                cv.add(j)


if __name__ == "__main__":
    unittest.main()
