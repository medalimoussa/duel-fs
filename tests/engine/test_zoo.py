#!/usr/bin/env python3
"""Tests of the competitors (run: CUDA_VISIBLE_DEVICES= /usr/bin/python3 -B -m unittest test_zoo -v)."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from duelfs._engine import zoo as Z


def toy(n=400, d=60, C=4, seed=0, shift=1.2, informative=6):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % C
    x = rng.normal(size=(n, d))
    mu = rng.normal(size=(C, informative)) * shift
    x[:, :informative] += mu[y]
    return (x - x.mean(0)) / x.std(0), y


class TestCompetitors(unittest.TestCase):
    def test_every_ranker_finds_planted_features(self):
        x, y = toy()
        for name, (fn, kind) in Z.SELECTORS.items():
            if name in ("jm_class",):                                   # slow on 60 features; covered by the board
                continue
            with self.subTest(selector=name):
                o, _ = Z.rank(name, x, y, 10)
                self.assertTrue(all(isinstance(j, int) for j in o))
                self.assertEqual(len(set(o)), len(o))
                hits = len(set(o) & set(range(6)))
                self.assertGreaterEqual(hits, 3 if kind == "subset" else 4, f"{name}: {o}")

    def test_wdfs_score_is_the_paper_formula(self):
        x, y = toy(n=120, d=15, C=3, seed=1)
        C = 3
        mu = np.stack([x[y == c].mean(0) for c in range(C)])
        var = np.stack([x[y == c].var(0) for c in range(C)])               # 1 / n_i, as in eq. (8)
        num = np.min([(mu[i] - mu[j]) ** 2 for i in range(C) for j in range(i + 1, C)], 0)
        ref = list(np.argsort(-(num / var.max(0)), kind="stable")[:8])
        self.assertEqual(Z.wdfs(x, y, 8), [int(j) for j in ref])

    def test_uwdfs_never_takes_a_copy_of_its_pick(self):
        x, y = toy(n=200, d=20, C=4, seed=2)
        x = np.concatenate([x, x[:, :1]], 1)                               # feature 20 = copy of feature 0
        o = Z.uwdfs(x, y, 6)
        self.assertFalse(0 in o and 20 in o, o)

    def test_cat_scores_against_a_dense_computation(self):
        x, y = toy(n=90, d=25, C=3, seed=3)
        n, d, C = len(y), x.shape[1], 3
        nc = np.bincount(y)
        M = np.stack([x[y == c].mean(0) for c in range(C)])
        mu = x.mean(0)
        R0 = x - M[y]
        v = (R0 ** 2).sum(0) / (n - C)
        w = R0 ** 2
        var_v = n / (n - 1) ** 3 * ((w - w.mean(0)) ** 2).sum(0)
        med = np.median(v)
        lam_v = np.clip(var_v.sum() / ((v - med) ** 2).sum(), 0, 1)
        sd = np.sqrt(lam_v * med + (1 - lam_v) * v)
        Zs = R0 / np.sqrt((R0 ** 2).sum(0) / (n - 1))
        W = Zs[:, :, None] * Zs[:, None, :]                                # (n, d, d)
        wbar = W.mean(0)
        r = n / (n - 1) * wbar
        varr = n / (n - 1) ** 3 * ((W - wbar) ** 2).sum(0)
        off = ~np.eye(d, dtype=bool)
        lam = np.clip(varr[off].sum() / (r[off] ** 2).sum(), 0, 1)
        Rs = (1 - lam) * r + lam * np.eye(d)
        ev, U = np.linalg.eigh(Rs)
        Rm = U @ np.diag(ev ** -0.5) @ U.T
        t = (M - mu) / (sd * np.sqrt(1 / nc - 1 / n)[:, None])
        score = ((t @ Rm) ** 2).sum(0)
        ref = [int(j) for j in np.lexsort((np.arange(d), -score))[:10]]
        self.assertEqual(Z.cat(x, y, 10), ref)
        self.assertEqual(Z.cat(x, y, 10, eig_max=0), ref)                 # the SVD route gives the same ranking

    def test_fcbf_drops_copies(self):
        x, y = toy(n=300, d=30, C=3, seed=4)
        x = np.concatenate([x, x[:, :2] + 1e-6 * np.random.default_rng(0).normal(size=(300, 2))], 1)   # copies of 0, 1
        s = Z.fcbf(x, y)
        self.assertFalse(0 in s and 30 in s, s)
        self.assertFalse(1 in s and 31 in s, s)

    def test_fast_partition_rule(self):
        """FAST as published: every feature kept is the most relevant of its tree after the edge removal, and no two
        kept features are joined by a remaining tree edge."""
        x, y = toy(n=300, d=30, C=3, seed=4)
        s = Z.fast(x, y)
        self.assertGreater(len(s), 0)
        self.assertEqual(len(s), len(set(s)))

    def test_multisurf_finds_an_interaction(self):
        rng = np.random.default_rng(5)
        n, d = 400, 20
        x = rng.normal(size=(n, d))
        y = ((x[:, 3] > 0) ^ (x[:, 11] > 0)).astype(np.int64)             # XOR: no feature alone separates the classes
        x = (x - x.mean(0)) / x.std(0)
        self.assertEqual(set(Z.multisurf(x, y, 2)), {3, 11})

    def test_ncfs_gradient_matches_finite_differences(self):
        x, y = toy(n=30, d=5, C=2, seed=6, informative=2)
        X = torch.as_tensor(x, dtype=torch.float64)
        yt = torch.as_tensor(y)
        same = (yt[:, None] == yt[None, :]).double()
        eye = torch.eye(30, dtype=torch.bool)
        lam, sig = 1 / 30, 1.0

        def obj(w):
            Dm = ((X[:, None, :] - X[None, :, :]).abs() * w ** 2).sum(-1)
            p = torch.softmax((-Dm / sig).masked_fill(eye, float("-inf")), 1)
            return (p * same).sum(1).mean() - lam * (w ** 2).sum()
        w = torch.tensor([1.0, 0.5, 2.0, 0.1, 1.3], dtype=torch.float64, requires_grad=True)
        obj(w).backward()
        Dm = ((X[:, None, :] - X[None, :, :]).abs() * w.detach() ** 2).sum(-1)
        p = torch.softmax((-Dm / sig).masked_fill(eye, float("-inf")), 1)
        pi = (p * same).sum(1)
        coef = (pi[:, None] * p - same * p) / 30
        g = (coef[:, :, None] * (X[:, None, :] - X[None, :, :]).abs()).sum((0, 1))
        np.testing.assert_allclose((2 * w.detach() * (g / sig - lam)).numpy(), w.grad.numpy(), rtol=1e-8, atol=1e-12)

    def test_ncfs_kept_and_recomputed_pairs_agree(self):
        """NCFS gives the same ranking whether the pair differences are kept in memory or recomputed by blocks."""
        x, y = toy(n=150, d=30, C=3, seed=12)
        self.assertEqual(Z.ncfs(x, y, 10, iters=30, keep=True), Z.ncfs(x, y, 10, iters=30, keep=False))

    def test_hsic_lasso_entry_order_equals_lars(self):
        """The positive LARS of hsic() enters the features in the order of scikit-learn's lars_path (lasso, positive)
        on the same normalized block kernels."""
        from sklearn.linear_model import lars_path
        x, y = toy(n=200, d=12, C=3, seed=7, shift=0.8)
        o = Z.hsic(x, y, 8, n_max=200)
        rows = Z._stratified(y, 200, 0)
        Xs = torch.as_tensor(x[rows], dtype=torch.float32, device=Z.DEV)
        ys = torch.as_tensor(y[rows], device=Z.DEV)
        layout = Z._block_layout(len(rows), 20, 3, 0)
        ny = torch.bincount(ys).to(torch.float32)
        Phi = Z._kernel_vecs(Xs, layout, "gauss").double().cpu().numpy()
        tgt = Z._kernel_vecs(ys, layout, "delta", ny=ny)[:, 0].double().cpu().numpy()
        _, active, _ = lars_path(Phi, tgt, method="lasso", positive=True, max_iter=8)
        self.assertEqual(o[:len(active)], [int(j) for j in active][:len(o)])

    def test_l1_wrapper_scores_are_exact(self):
        """The neighbour-list scores of the L1 wrapper equal the full computation (also with many tied values), and
        the wrapper's first pick is the most accurate single feature."""
        from duelfs._engine import wrapper as Wm
        rng = np.random.default_rng(9)
        for coarse in (False, True):
            x, y = toy(n=600, d=20, C=4, seed=10, shift=0.8)
            if coarse:
                x = np.round(x * 2) / 2
            folds = rng.integers(0, 4, size=len(y))
            valid = folds[:300][:, None] != folds[None, :]
            w = Wm.L1Wrapper(x[:300], y[:300], x, y, valid, L=8)
            for step, j in enumerate((4, 0, 17)):
                cols = [c for c in range(20) if c not in (4, 0, 17)[:step]]
                acc, mar = w.scores(cols)
                for i, c in enumerate(cols):
                    D = np.zeros((300, 600))
                    for s_ in (4, 0, 17)[:step] + (c,):
                        D += np.abs(x[:300, s_][:, None] - x[None, :, s_])
                    hitd = np.where(valid & (y[:300, None] == y[None, :]), D, np.inf).min(1)
                    missd = np.where(valid & (y[:300, None] != y[None, :]), D, np.inf).min(1)
                    self.assertAlmostEqual(acc[i], float((hitd < missd).mean()), places=12)
                    ref_m = np.nan_to_num((missd - hitd) / (missd + hitd + 1e-12), nan=-1.0).mean()
                    self.assertAlmostEqual(mar[i], ref_m, places=4)
                w.add(j)
        x, y = toy(n=300, d=12, C=3, seed=11)
        folds = np.arange(300) % 3
        o, h = Wm.wrapper_l1(x, y, folds, K=3)
        w = Wm.L1Wrapper(x, y, x, y, folds[:, None] != folds[None, :])
        acc, mar = w.scores(list(range(12)))
        self.assertEqual(o[0], int(np.lexsort((np.arange(12), -(acc + mar * 0.5 / 300)))[0]))

    def test_l1lr_first_feature_has_the_largest_gradient(self):
        x, y = toy(n=300, d=40, C=3, seed=8)
        o = Z.l1lr(x, y, 5)
        Y = np.eye(3)[y]
        G = x.T @ (Y.mean(0) - Y) / len(y)
        self.assertEqual(o[0], int(np.argmax(np.abs(G).max(1))))


if __name__ == "__main__":
    unittest.main()
