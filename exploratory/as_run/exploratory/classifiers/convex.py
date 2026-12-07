#!/usr/bin/env python3
"""Two linear classifiers of scikit-learn solved in PyTorch for many problems at once, for the part of the classifier
study that waits for the GPU (PLAN.md, Record entry of 2026-11-27): STex and ALOT, and the hybrid views.

  lr    LogisticRegression(): L2 penalty, C = 1, intercepts not penalised; binomial loss for two classes, multinomial
        (softmax) loss otherwise. Objective per problem: sum of the log-losses + ||W||^2 / (2 C).
  lsvm  LinearSVC(): squared hinge, L2, C = 1, one classifier per class against the rest, the intercept penalised as a
        weight (intercept_scaling = 1). Objective per class: (||w||^2 + b^2) / 2 + C * sum max(0, 1 - y (w.x + b))^2.

Both objectives are convex with one optimum, so the solver does not matter: L-BFGS (strong Wolfe line search) is run to
a much tighter tolerance than scikit-learn's default. test_convex.py checks the predictions against scikit-learn.

A problem = (number of leading columns k, set of TRAIN rows). solve(kind, X, y, C, sizes, rows) returns a function
giving, for query rows, the predicted class under every problem. A class without TRAIN rows in a problem is never
predicted there (scikit-learn would not know it)."""
from __future__ import annotations

import math

import torch

F64 = torch.float64


def solve(kind, X, y, C, sizes, rows=None, reg_C=1.0, tol=1e-7, max_iter=4000, history=30, init=None, dtype=F64):
    """X (n, K) TRAIN rows, columns in ranking order; y (n,) labels 0..C-1; sizes: list of k (problem p uses the first
    sizes[p] columns); rows: None or (P, n) boolean, True where the row belongs to the TRAIN part of problem p.
    init: None or (W, b) of an earlier call with the same shapes, to start from (a solution on fewer columns, for example).
    dtype: 64-bit floats by default; a 32-bit call (much faster on a GPU) gives a starting point for a 64-bit call.
    Returns predict(Xq) -> (P, m) predicted classes, and info (evaluations, largest gradient entry, the solution W, b)."""
    X = X.to(dtype)
    n, K = X.shape
    P = len(sizes)
    dev = X.device
    k = torch.as_tensor(sizes, device=dev)
    M = (torch.arange(K, device=dev)[None, :] < k[:, None]).to(dtype)                    # (P, K) columns used
    S = torch.ones(P, n, dtype=dtype, device=dev) if rows is None else rows.to(dtype)      # (P, n) rows used
    npos = S.sum(1)                                                                    # rows of each problem
    Y = torch.zeros(n, C, dtype=dtype, device=dev)
    Y[torch.arange(n, device=dev), y] = 1.0
    present = (S @ Y) > 0                                                              # (P, C)
    binary = C == 2 and kind == "lr"
    Co = 1 if binary else C
    W = torch.zeros(P, Co, K, dtype=dtype, device=dev)
    b = torch.zeros(P, Co, dtype=dtype, device=dev)
    if init is not None:
        W, b = init[0].clone(), init[1].clone()
    W.requires_grad_(True)
    b.requires_grad_(True)
    neg = torch.where(present, torch.zeros(P, C, dtype=dtype, device=dev), torch.full((P, C), -math.inf, dtype=dtype, device=dev))

    def scores(Xq, Wd, bd):
        return torch.einsum("mk,pck->pmc", Xq, Wd * M[:, None, :]) + bd[:, None, :]    # (P, m, Co)

    def objective():
        Z = scores(X, W, b)
        Wm = W * M[:, None, :]
        if kind == "lr":
            if binary:
                z = Z[:, :, 0]
                loss = (torch.nn.functional.softplus(z) - Y[None, :, 1] * z)
            else:
                Zm = Z + neg[:, None, :]
                loss = torch.logsumexp(Zm, 2) - (Z * Y[None, :, :]).sum(2)
            f = (S * loss).sum(1) + (Wm ** 2).sum((1, 2)) / (2.0 * reg_C)
        else:
            T = 2.0 * Y[None, :, :] - 1.0                                              # +1 for the class, -1 for the rest
            h = torch.clamp(1.0 - T * Z, min=0.0) ** 2
            h = h * present[:, None, :].to(dtype)                                        # an absent class is not fitted
            f = reg_C * (S[:, :, None] * h).sum((1, 2)) + 0.5 * ((Wm ** 2).sum((1, 2)) + (b ** 2 * present.to(dtype)).sum(1))
        return (f / npos).sum()                                                        # each problem scaled by its rows

    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5), tolerance_grad=tol,
                            tolerance_change=1e-14, history_size=history, line_search_fn="strong_wolfe")
    state = {"it": 0}

    def closure():
        opt.zero_grad()
        f = objective()
        f.backward()
        state["it"] += 1
        return f

    opt.step(closure)
    opt.zero_grad()
    f = objective()
    f.backward()
    gmax = float(max(W.grad.abs().max(), b.grad.abs().max()))
    Wd, bd = W.detach(), b.detach()

    def predict(Xq):
        Z = scores(Xq.to(dtype), Wd, bd)
        if binary:
            return (Z[:, :, 0] > 0).long()
        return (Z + neg[:, None, :]).argmax(2)

    return predict, dict(evaluations=state["it"], gradient=gmax, W=Wd, b=bd)
